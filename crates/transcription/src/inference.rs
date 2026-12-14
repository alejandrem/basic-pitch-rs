//! Orquestacion de la inferencia sobre archivos de audio.

use std::path::Path;

use basic_pitch_audio_io::decode_file;
use basic_pitch_audio_preprocess::{
    resample, to_mono, AudioWindows, Window, AUDIO_N_SAMPLES, AUDIO_SAMPLE_RATE, FFT_HOP, HOP_SIZE,
};
use basic_pitch_model::BasicPitchModel;
use candle_core::{Device, Tensor};
use rayon::prelude::*;

use crate::note_detection::{output_to_notes_polyphonic, NoteEvent, N_NOTES};
use crate::pitch_bend::PitchBendEstimator;
use crate::stitching::{
    expected_frames, frame_to_time, ModelUnwrapper, ReconstructedOutput, N_OVERLAPPING_FRAMES,
};
use crate::InferenceConfig;
use basic_pitch_midi_io::MidiWriteError;

/// Error durante la transcripcion.
#[derive(Debug, thiserror::Error)]
pub enum TranscriptionError {
    /// Error al decodificar el audio.
    #[error("error de audio: {0}")]
    Audio(#[from] basic_pitch_audio_io::DecodeError),

    /// Error al remuestrear.
    #[error("error de remuestreo: {0}")]
    Resample(#[from] basic_pitch_audio_preprocess::ResampleError),

    /// Error del modelo.
    ///
    /// Las variantes grandes van encuadradas (`Box`) para que el enum no
    /// ocupe mas de lo necesario en cada `Result` que lo devuelve.
    #[error("error del modelo: {0}")]
    Model(#[source] Box<basic_pitch_model::ModelError>),

    /// Error del frontend acustico (CQT, NormalizedLog, BatchNorm o
    /// Harmonic Stacking).
    #[error("error del frontend acustico: {0}")]
    Frontend(#[source] Box<basic_pitch_model::FrontendError>),

    /// Error de Candle.
    #[error("error de Candle: {0}")]
    Candle(#[from] candle_core::Error),

    /// Error en la reconstruccion temporal.
    #[error("error en la reconstruccion temporal: {0}")]
    Stitching(#[from] crate::stitching::StitchingError),

    /// El archivo no existe.
    #[error("no se encontro el archivo: {0}")]
    NotFound(String),

    /// Error al escribir la salida.
    #[error("error de salida: {0}")]
    Io(#[from] std::io::Error),

    /// Error al generar el MIDI.
    #[error("error al generar el MIDI: {0}")]
    Midi(#[from] MidiWriteError),

    /// Una salida del modelo tiene una forma que el posprocesado no espera.
    ///
    /// Aparece, por ejemplo, con un modelo distinto del previsto o con unos
    /// pesos corruptos. Antes era un `panic!` dentro de la biblioteca.
    #[error("forma inesperada en la salida del modelo: {0}")]
    UnexpectedShape(String),

    /// Se pidio un dispositivo de ejecucion que esta compilacion no soporta.
    #[error("dispositivo no soportado: {0}")]
    UnsupportedDevice(String),
}

impl From<basic_pitch_model::ModelError> for TranscriptionError {
    fn from(error: basic_pitch_model::ModelError) -> Self {
        TranscriptionError::Model(Box::new(error))
    }
}

impl From<basic_pitch_model::FrontendError> for TranscriptionError {
    fn from(error: basic_pitch_model::FrontendError) -> Self {
        TranscriptionError::Frontend(Box::new(error))
    }
}

/// El resultado de una transcripcion.
#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    /// Eventos de nota detectados, ordenados por tiempo.
    pub notes: Vec<NoteEvent>,
    /// Archivo MIDI generado en memoria, listo para guardar o enviar.
    pub midi_data: Vec<u8>,
    /// Duracion del audio, en segundos.
    pub duration_seconds: f64,
}

/// El motor de transcripcion.
#[derive(Debug, Clone)]
pub struct Transcriber {
    /// Modelo neuronal.
    pub model: BasicPitchModel,
    /// Configuracion de la inferencia.
    pub config: InferenceConfig,
}

impl Transcriber {
    /// Crea un transcriptor a partir de un modelo ya cargado.
    pub fn new(model: BasicPitchModel, config: InferenceConfig) -> Self {
        Self { model, config }
    }

    /// Dispositivo de ejecucion del modelo.
    ///
    /// La implementacion actual es CPU-only.
    pub fn device(&self) -> &Device {
        &self.model.device
    }

    /// Carga el modelo desde un directorio y crea el transcriptor.
    ///
    /// La variable de entorno `BASIC_PITCH_DEVICE` permite elegir el
    /// dispositivo: `cpu` (por defecto), `cuda` o `cuda:0`. Para CUDA hay que
    /// compilar con `--features cuda`.
    pub fn load(model_dir: &Path) -> Result<Self, TranscriptionError> {
        match std::env::var("BASIC_PITCH_DEVICE") {
            Ok(name) if !name.is_empty() && name != "cpu" => {
                Self::load_with_device_name(model_dir, &name)
            }
            _ => {
                let model = basic_pitch_model::load_model(model_dir)?;
                Ok(Self::new(model, InferenceConfig::default()))
            }
        }
    }

    /// Carga el modelo indicando el dispositivo de ejecucion.
    ///
    /// `Device::Cuda` solo existe si Candle se compiló con `--features cuda`;
    /// en otro caso el llamante ni siquiera puede construir el dispositivo.
    pub fn load_with_device(model_dir: &Path, device: Device) -> Result<Self, TranscriptionError> {
        let model = basic_pitch_model::load_model_with_device(model_dir, device)?;
        Ok(Self::new(model, InferenceConfig::default()))
    }

    /// Carga el modelo a partir del nombre del dispositivo (`cpu`, `cuda`,
    /// `cuda:0`). Pensado para variables de entorno y configuracion.
    pub fn load_with_device_name(model_dir: &Path, name: &str) -> Result<Self, TranscriptionError> {
        Self::load_with_device(model_dir, parse_device(name)?)
    }

    /// Transcribe un archivo de audio.
    ///
    /// La cadena de operaciones es la de la referencia:
    /// decodificar -> mono (promedio) -> remuestrar -> ventanas.
    pub fn transcribe<P: AsRef<Path>>(
        &self,
        audio_path: P,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        let audio_path = audio_path.as_ref();
        if !audio_path.exists() {
            return Err(TranscriptionError::NotFound(
                audio_path.display().to_string(),
            ));
        }

        // 1. Decodificacion.
        let decoded = decode_file(audio_path)?;

        // 2. Conversion a mono por promedio, ANTES del remuestreo.
        let mono = to_mono(&decoded);

        // 3. Remuestreo a 22.050 Hz con soxr.
        let resampled = resample(&mono.samples, mono.sample_rate, AUDIO_SAMPLE_RATE)?;

        let duration_seconds = resampled.len() as f64 / AUDIO_SAMPLE_RATE as f64;

        // 4. Ventaneo.
        let windows = AudioWindows::new(resampled, AUDIO_SAMPLE_RATE);

        // 5. Inferencia y reconstruccion.
        let predictions = self.run_model(&windows)?;
        let notes = self.to_notes(&predictions)?;

        // Generacion del MIDI en memoria (Fase 12): el resultado lleva los
        // bytes listos para guardarlos o enviarlos sin tocar el sistema de
        // archivos. El escritor se configura con el tempo y la politica de
        // pitch bends de la configuracion.
        let mut writer = basic_pitch_midi_io::MidiWriter::new();
        writer.tempo = self.config.midi_tempo;
        writer.multiple_pitch_bends = self.config.multiple_pitch_bends;
        let midi_data = writer.to_bytes(&notes)?;

        Ok(TranscriptionResult {
            notes,
            midi_data,
            duration_seconds,
        })
    }

    /// Ejecuta el modelo sobre cada ventana y reconstruye las predicciones.
    ///
    /// Cada ventana pasa por el frontend acustico completo:
    ///
    /// ```text
    /// audio (43844)
    ///   -> CQT              (1, 172, 309)
    ///   -> NormalizedLog    (1, 172, 309)
    ///   -> BatchNorm inicial(1, 172, 309)
    ///   -> HarmonicStacking (1, 8, 172, 264)   NCHW
    ///   -> BasicPitchModel::forward(...)        -> note, onset, contour
    /// ```
    ///
    /// # Memoria
    ///
    /// La salida cruda de cada ventana (172 frames) se suelta en cuanto se
    /// incorpora a la reconstruccion, pero la reconstruccion conserva los 142
    /// frames utiles de cada ventana hasta `finish()`. El consumo de memoria
    /// sigue siendo **lineal con la duracion**: unos 244 KiB por ventana, del
    /// orden de 500 MiB por hora de audio, es decir, solo un 17 % menos que
    /// acumular las salidas completas (296 KiB por ventana). A eso se suman
    /// las copias temporales de `to_notes` y el audio decodificado.
    ///
    /// Ademas, la deteccion de notas trabaja sobre la matriz completa, asi que
    /// un procesado en streaming de verdad exigiria redisenarla. Es adecuado
    /// para canciones; para audios de varias horas habria que trocear el
    /// archivo.
    fn run_model(&self, windows: &AudioWindows) -> Result<ReconstructedOutput, TranscriptionError> {
        // El numero de frames que sobreviven se conoce **antes** de inferir:
        // depende solo de la longitud del audio.
        let n_frames = expected_frames(windows.original_length(), HOP_SIZE);
        let mut reconstruccion = ModelUnwrapper::new(n_frames, N_OVERLAPPING_FRAMES);

        if self.model.device.is_cpu() && windows.len() > 1 {
            // Cada ventana es independiente. Se procesan en tandas del tamano
            // del pool: paraleliza sin acumular todas las salidas a la vez
            // (la reconstruccion ya conserva ~244 KiB por ventana).
            let chunk = rayon::current_num_threads().max(1);
            for start in (0..windows.len()).step_by(chunk) {
                let end = (start + chunk).min(windows.len());
                let salidas: Vec<Result<basic_pitch_model::ModelOutput, TranscriptionError>> =
                    (start..end)
                        .into_par_iter()
                        .map(|index| self.run_window(&windows.window(index)))
                        .collect();
                for salida in salidas {
                    reconstruccion.push(&salida?)?;
                }
            }
        } else {
            // GPU: se agrupan ventanas en un solo forward para amortizar los
            // lanzamientos de kernels y las transferencias.
            for start in (0..windows.len()).step_by(GPU_BATCH_WINDOWS) {
                let end = (start + GPU_BATCH_WINDOWS).min(windows.len());
                let batch = end - start;
                let mut samples = Vec::with_capacity(batch * AUDIO_N_SAMPLES);
                for index in start..end {
                    samples.extend_from_slice(&windows.window(index).samples);
                }
                let armonica = self.model.frontend.forward_batch(&samples, batch)?;
                let salida = self.model.forward(&armonica)?;
                for offset in 0..batch {
                    reconstruccion.push(&take_batch(&salida, offset)?)?;
                }
            }
        }

        Ok(reconstruccion.finish()?)
    }

    /// Una ventana completa: frontend acustico + red neuronal.
    fn run_window(
        &self,
        ventana: &Window,
    ) -> Result<basic_pitch_model::ModelOutput, TranscriptionError> {
        let armonica = self.model.frontend.forward(&ventana.samples)?;
        Ok(self.model.forward(&armonica)?)
    }

    /// Convierte las predicciones en eventos de nota.
    ///
    /// La deteccion polifonica es la de `output_to_notes_polyphonic` del
    /// upstream (Fase 9).
    ///
    /// Las notas se detectan sobre la salida **note** y los onsets sobre la
    /// salida **onset**: las dos tienen 88 valores por frame. El contour
    /// (264 valores) no interviene aqui: solo se usa para el pitch bend
    /// (Fase 10) y para saber cuantos frames hay.
    fn to_notes(
        &self,
        predictions: &ReconstructedOutput,
    ) -> Result<Vec<NoteEvent>, TranscriptionError> {
        let n_freqs = N_NOTES;
        let frames = a_vec(&predictions.note)?;
        let onsets = a_vec(&predictions.onset)?;
        let n_frames = frames.len() / n_freqs;
        if n_frames * n_freqs != frames.len() || onsets.len() != frames.len() {
            return Err(TranscriptionError::UnexpectedShape(format!(
                "note tiene {} valores y onset {}; se esperaba un multiplo de {n_freqs} y que coincidieran",
                frames.len(),
                onsets.len()
            )));
        }

        let notas = output_to_notes_polyphonic(
            &frames,
            &onsets,
            n_frames,
            n_freqs,
            &self.config.note_detection,
        );

        // --- El pitch bend (Fase 10) ---
        //
        // La salida de contornos tiene tres bins por semitono, con lo que
        // se puede estimar como se mueve la afinacion DENTRO de una nota.
        //
        // El estimador trabaja con la matriz de contornos por FILAS (una
        // por frame), asi que se construye desde la salida reconstruida.
        let contornos = a_vec(&predictions.contour)?;
        if contornos.len() % basic_pitch_cqt::N_FREQ_BINS_CONTOURS != 0 {
            return Err(TranscriptionError::UnexpectedShape(format!(
                "contour tiene {} valores, que no es múltiplo de {}",
                contornos.len(),
                basic_pitch_cqt::N_FREQ_BINS_CONTOURS
            )));
        }
        let estimador = PitchBendEstimator::default();

        // Las notas con sus bends, en el formato que espera el upstream:
        // (inicio, final, pitch, amplitud, bends).
        let con_bends: Vec<NotaConBend> = notas
            .into_iter()
            .map(|nota| {
                let inicio = frame_to_time(
                    nota.start_frame,
                    AUDIO_SAMPLE_RATE,
                    FFT_HOP,
                    AUDIO_N_SAMPLES,
                );
                let final_ =
                    frame_to_time(nota.end_frame, AUDIO_SAMPLE_RATE, FFT_HOP, AUDIO_N_SAMPLES);
                // Los bends se guardan en unidades de 1/3 de semitono,
                // que es lo que devuelve el upstream en
                // `get_pitch_bends`. La conversion a ticks de MIDI
                // ocurre al escribir el fichero, que es donde la hace el
                // upstream tambien (`note_events_to_midi`).
                let shifts = estimador.estimate(
                    &contornos,
                    basic_pitch_cqt::N_FREQ_BINS_CONTOURS,
                    nota.start_frame,
                    nota.end_frame,
                    nota.pitch,
                );
                let bends = if shifts.is_empty() {
                    None
                } else {
                    Some(shifts)
                };
                (inicio, final_, nota.pitch, nota.amplitude, bends)
            })
            .collect();

        Ok(con_bends
            .into_iter()
            .map(|(inicio, final_, pitch, amplitud, bends)| {
                NoteEvent::from_amplitude(inicio, final_, pitch, amplitud).with_pitch_bend(bends)
            })
            .collect())
    }
}

/// Una nota con su secuencia de pitch bend.
///
/// El tipo es el intermedio entre la deteccion (que produce notas en
/// frames) y el evento musical (que lleva tiempos y velocidad).
type NotaConBend = (f64, f64, u8, f32, Option<Vec<i16>>);

/// Aplana un tensor a un vector `f32` en orden row-major.
/// Traduce un nombre de dispositivo a [`Device`].
fn parse_device(name: &str) -> Result<Device, TranscriptionError> {
    match name {
        "cpu" => Ok(Device::Cpu),
        "cuda" | "cuda:0" => {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(0).map_err(TranscriptionError::Candle)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(TranscriptionError::UnsupportedDevice(format!(
                    "{name} (compila con --features cuda)"
                )))
            }
        }
        other => Err(TranscriptionError::UnsupportedDevice(other.to_string())),
    }
}

/// Ventanas agrupadas por pasada en GPU.
const GPU_BATCH_WINDOWS: usize = 8;

/// Extrae la salida de una ventana concreta de un lote.
fn take_batch(
    output: &basic_pitch_model::ModelOutput,
    index: usize,
) -> Result<basic_pitch_model::ModelOutput, TranscriptionError> {
    Ok(basic_pitch_model::ModelOutput {
        note: take_batch_tensor(&output.note, index)?,
        onset: take_batch_tensor(&output.onset, index)?,
        contour: take_batch_tensor(&output.contour, index)?,
    })
}

fn take_batch_tensor(tensor: &Tensor, index: usize) -> Result<Tensor, TranscriptionError> {
    // Se conserva el eje de batch (tamano 1): la reconstruccion espera rango 3.
    tensor.dims3()?;
    Ok(tensor.narrow(0, index, 1)?)
}

fn a_vec(tensor: &Tensor) -> Result<Vec<f32>, TranscriptionError> {
    Ok(tensor.flatten_all()?.to_vec1::<f32>()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn el_nombre_cpu_es_la_cpu() {
        assert!(matches!(parse_device("cpu"), Ok(Device::Cpu)));
    }

    #[test]
    fn un_dispositivo_desconocido_es_un_error_claro() {
        let error = parse_device("tpu").unwrap_err();
        assert!(error.to_string().contains("tpu"));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_sin_compilar_la_feature_explica_como_activarla() {
        let error = parse_device("cuda").unwrap_err();
        assert!(error.to_string().contains("--features cuda"));
    }
}
