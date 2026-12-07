default:
    podman run --rm -e IDC_SCALE -v "$PWD":/work -w /work $(podman build -q .) make all

check:
    podman run --rm -e IDC_SCALE -v "$PWD":/work -w /work $(podman build -q .) make check

# The slow segmentation step (about 4 hours): colour rule + DINOv2 on every exposed sensor.
# Its results are committed in results/dino/, so plain `just` does not need it.
dino:
    podman run --rm -e IDC_SCALE -e TORCH_HOME=/work/build/torch -v "$PWD":/work -w /work $(podman build -q .) make dino
