# CUDA en Windows (GPU opcional)

La aceleración por GPU es opcional: la compilación por defecto es CPU y no
necesita nada de esto. Esta guía sirve para compilar y ejecutar con
`--features cuda`.

## Requisitos

- GPU NVIDIA con driver reciente.
- **CUDA Toolkit 13.4**. `cudarc 0.19` (la versión que usa Candle 0.11) soporta
  hasta CUDA 13.4; una 13.5 falla con "Unsupported cuda toolkit version".
- Visual Studio 2022 con el compilador de C++ (`cl.exe`).

## Opción A: instalar el toolkit (admin)

Instala CUDA 13.4 desde el archivo de NVIDIA y compila:

```powershell
cargo check -p basic-pitch-model --features cuda
```

## Opción B: sin admin, ensamblando los componentes

NVIDIA publica cada componente del toolkit como ZIP en
`https://developer.download.nvidia.com/compute/cuda/redist/`. No hace falta
instalar nada en el sistema: se extraen en una carpeta de usuario.

Componentes necesarios:

| Componente | Para qué |
|---|---|
| `cuda_nvcc` | `nvcc`, `ptxas`, `cicc` |
| `libnvvm` | backend de `nvcc` |
| `cuda_cudart` | cabeceras y runtime (`cudart64_13.dll`) |
| `cuda_crt` | cabeceras del runtime de C |
| `cccl` | CUB/Thrust (los kernels de Candle los incluyen) |
| `cuda_nvrtc` | `nvrtc.lib`, que Candle enlaza |
| `libcublas` | cuBLAS (matmuls) |
| `libcurand` | cuRAND (RNG de Candle) |

```powershell
$tmp = "$env:TEMP\cuda-redist"
$home2 = "$tmp\cuda-home"
New-Item -ItemType Directory -Force $tmp, $home2 | Out-Null

# El JSON lista la ruta y el tamaño de cada componente para 13.4.x
curl.exe -sL -o "$tmp\redistrib.json" `
  "https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.1.json"

# Descarga y extrae cada ZIP, y mezcla su contenido en cuda-home
# (ver el script usado en la máquina de desarrollo).
```

El contenido de cada ZIP tiene un directorio raíz propio con `bin/`,
`include/` y `lib/`; hay que mezclarlos todos en una sola carpeta.

## Compilar y ejecutar

```powershell
$cudaHome = "$env:TEMP\cuda-redist\cuda-home"
$env:CUDA_PATH = $cudaHome
$env:CUDA_HOME = $cudaHome
$env:PATH = "$cudaHome\bin;$cudaHome\bin\x64;$cudaHome\nvvm\bin;$env:PATH"
# MSVC necesita el preprocesador estándar para las cabeceras de CUDA
$env:CL = "/Zc:preprocessor"

cargo build --release --features cuda
$env:BASIC_PITCH_DEVICE = "cuda"
.\target\release\basic-pitch.exe transcribe cancion.mp3 -o cancion.mid
```

`BASIC_PITCH_DEVICE` acepta `cpu` (por defecto), `cuda` o `cuda:0`.

## Qué está cubierto por tests

- La equivalencia lote vs ventana a ventana se prueba en CPU
  (`cargo test -p basic-pitch-cqt el_batch`) y corre en CI.
- La compilación CUDA y la ejecución real en GPU **no** corren en CI: los
  runners no tienen GPU. Se verifican en local.
- En la RTX 4050 Laptop, `vocadito_10.wav` da una salida MIDI idéntica (mismo
  SHA-256) en CPU de 1 hilo, CPU paralelo y GPU.
