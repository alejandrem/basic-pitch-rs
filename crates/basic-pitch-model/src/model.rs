//! El modelo completo y su ejecucion.
//!
//! # Separacion entre frontend acustico y red neuronal
//!
//! La red neuronal **no** recibe audio. Recibe la representacion armonica que
//! produce el frontend acustico. El pipeline completo es:
//!
//! ```text
//! audio (batch, 43844, 1)
//!   -> CQT             (batch, 172, 309)      [crate basic-pitch-cqt]
//!   -> NormalizedLog   (batch, 172, 309)
//!   -> BatchNorm       (batch, 172, 309, 1)
//!   -> HarmonicStacking(batch, 8, 172, 264)  [NCHW en Candle]
//!   -> BasicPitchModel::forward(...)
//!        -> note, onset, contour
//! ```
//!
//! La implementacion del frontend acustico llega en la Fase 4 (P2). Este
//! modulo solo cubre la parte neuronal.

use basic_pitch_cqt::CqtKernels;
use candle_core::{Device, Tensor};

use crate::config::ModelConfig;
use crate::contour::ContourBranch;
use crate::frontend::AcousticFrontend;
use crate::notes::NotesBranch;
use crate::onsets::OnsetBranch;
use crate::trace::ModelTrace;
use crate::weights::Weights;
use crate::ModelError;

/// Las tres salidas del modelo.
///
/// # Dimensiones
///
/// | Salida | Forma | Equivalente en TensorFlow |
/// |---|---|---|
/// | `note` | `(batch, 172, 88)` | `(batch, 172, 88)` |
/// | `onset` | `(batch, 172, 88)` | `(batch, 172, 88)` |
/// | `contour` | `(batch, 172, 264)` | `(batch, 172, 264)` |
///
/// Las tres son **salidas finales**, con el eje de canales ya eliminado, y por
/// eso su forma es la misma en los dos layouts: el orden es
/// **(tiempo, frecuencia)**, igual que en TensorFlow.
///
/// Los intermedios de cada rama, que si conservan el eje de canales, estan en
/// NCHW y estan documentados en los modulos `contour`, `notes` y `onsets`.
#[derive(Debug, Clone)]
pub struct ModelOutput {
    /// Activacion de notas: `(batch, 172, 88)`.
    pub note: candle_core::Tensor,
    /// Activacion de onsets: `(batch, 172, 88)`.
    pub onset: candle_core::Tensor,
    /// Contornos de frecuencia: `(batch, 172, 264)`.
    pub contour: candle_core::Tensor,
}

/// El modelo ICASSP 2022 de Basic Pitch.
#[derive(Debug, Clone)]
pub struct BasicPitchModel {
    /// Configuracion tecnica del modelo.
    pub config: ModelConfig,
    /// Frontend acustico: de audio a representacion armonica.
    pub frontend: AcousticFrontend,
    /// Rama de contornos.
    pub contour: ContourBranch,
    /// Rama de notas.
    pub notes: NotesBranch,
    /// Rama de onsets.
    pub onsets: OnsetBranch,
    /// Dispositivo de ejecucion.
    pub device: Device,
}

impl BasicPitchModel {
    /// Construye el modelo a partir de la configuracion, los pesos y los
    /// kernels de la CQT, en CPU.
    pub fn new(
        config: ModelConfig,
        weights: Weights,
        kernels: CqtKernels,
    ) -> Result<Self, ModelError> {
        Self::new_with_device(config, weights, kernels, Device::Cpu)
    }

    /// Construye el modelo en un dispositivo concreto (CPU, CUDA...).
    ///
    /// Pesos, kernels y parámetros de normalización se copian al dispositivo
    /// antes de construir las ramas, para que toda la inferencia ocurra allí.
    pub fn new_with_device(
        config: ModelConfig,
        weights: Weights,
        kernels: CqtKernels,
        device: Device,
    ) -> Result<Self, ModelError> {
        config.validate().map_err(ModelError::Config)?;
        let weights = weights.to_device(&device)?;
        let frontend =
            AcousticFrontend::new_with_device(kernels, &config, &weights, device.clone())?;
        Ok(Self {
            contour: ContourBranch::from_weights(&weights)?,
            notes: NotesBranch::from_weights(&weights)?,
            onsets: OnsetBranch::from_weights(&weights)?,
            config,
            frontend,
            device,
        })
    }

    /// Ejecuta la **red neuronal** sobre la representacion armonica.
    ///
    /// # Entrada
    ///
    /// `harmonic_stacked` es la salida de Harmonic Stacking, en NCHW:
    /// `(batch, 8, 172, 264)`, es decir:
    ///
    /// - `batch`: numero de ventanas,
    /// - `8`: canales armónicos (`[0.5, 1, 2, 3, 4, 5, 6, 7]`),
    /// - `172`: frames temporales,
    /// - `264`: bins de frecuencia (ya truncados desde 309).
    ///
    /// **No** se acepta audio aqui: el frontend acustico (CQT,
    /// NormalizedLog, BatchNorm inicial y Harmonic Stacking) es
    /// responsabilidad del crate `basic-pitch-cqt` y se aplica antes.
    ///
    /// # Salida
    ///
    /// Las tres salidas del modelo: `note`, `onset` y `contour`.
    pub fn forward(&self, harmonic_stacked: &Tensor) -> Result<ModelOutput, ModelError> {
        self.forward_with_trace(harmonic_stacked, None)
    }

    /// Ejecuta la red neuronal capturando los puntos de inspeccion de la
    /// Fase 7.
    ///
    /// Es **la misma implementacion** que `forward`: la traza recoge tensores
    /// que la red ya ha calculado, sin cambiar el camino de ejecucion ni un
    /// bit del resultado. No existe una segunda copia de la red que se
    /// pueda validar por error.
    ///
    /// Si `trace` es `None`, no se hace **ni una copia extra**: las ramas
    /// reciben `None` y no capturan nada.
    ///
    /// # Traza
    ///
    /// ```ignore
    /// let mut trace = ModelTrace::default();
    /// let salida = model.forward_with_trace(&harmonic, Some(&mut trace))?;
    /// ```
    pub fn forward_with_trace(
        &self,
        harmonic_stacked: &Tensor,
        trace: Option<&mut ModelTrace>,
    ) -> Result<ModelOutput, ModelError> {
        let dims = harmonic_stacked.dims4()?;
        let expected = (
            self.config.harmonic_stacking.n_output_freqs,
            self.config.audio.annot_n_frames,
        );
        if dims.1 != self.config.harmonic_stacking.harmonics.len()
            || dims.2 != expected.1
            || dims.3 != expected.0
        {
            return Err(ModelError::Config(format!(
                "la representacion armonica debe tener forma (batch, {}, {}, {}), tiene {:?}",
                self.config.harmonic_stacking.harmonics.len(),
                expected.1,
                expected.0,
                dims
            )));
        }

        let harmonic_stacked = harmonic_stacked.to_device(&self.device)?;

        // Las ramas escriben en un `Option<ModelTrace>` propio. Si el
        // llamante quiere la traza, se crea vacia y se le vuelca al
        // final; si no, las ramas reciben `None` y no hacen **ni una
        // copia extra**.
        let mut destino: Option<ModelTrace> = if trace.is_some() {
            Some(ModelTrace::default())
        } else {
            None
        };

        // --- Rama de contornos ---
        // (batch, 8, 172, 264) -> contour (batch, 172, 264)
        //                       -> x_contours_reduced (batch, 1, 172, 264)
        let (contour, x_contours_reduced) = self
            .contour
            .forward_with_trace(&harmonic_stacked, &mut destino)?;

        // --- Rama de notas ---
        // (batch, 1, 172, 264) -> note (batch, 172, 88)
        //                       -> x_notes_pre (batch, 1, 172, 88)
        let (note, x_notes_pre) = self
            .notes
            .forward_with_trace(&x_contours_reduced, &mut destino)?;

        // --- Rama de onsets ---
        // (batch, 8, 172, 264) + (batch, 1, 172, 88)
        //   -> concat en canales -> (batch, 33, 172, 88)
        //   -> onset (batch, 172, 88)
        let onset =
            self.onsets
                .forward_with_trace(&harmonic_stacked, &x_notes_pre, &mut destino)?;

        // Volcado de la traza al llamante. Los tensores se mueven, no se
        // copian.
        if let (Some(destino), Some(t)) = (destino, trace) {
            t.contour_conv = destino.contour_conv;
            t.contour_reduced = destino.contour_reduced;
            t.contour = destino.contour;
            t.notes_features = destino.notes_features;
            t.note = destino.note;
            t.onset_features = destino.onset_features;
            t.onset = destino.onset;
        }

        Ok(ModelOutput {
            note,
            onset,
            contour,
        })
    }
}
