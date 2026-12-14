#!/bin/bash
set -x
# Needs $JEPA_WORK/robotwin_dl with embodiments.zip, objects.zip and dataset/handover_block/piper_clean_50.zip
# from the Hugging Face dataset TianxingChen/RoboTwin2.0.
R=${JEPA_WORK:?set JEPA_WORK}; RT=$R/robotwin
mkdir -p $RT && cd $RT
[ -d RoboTwin ] || git clone -q https://github.com/RoboTwin-Platform/RoboTwin.git
cd RoboTwin && git checkout -q 11702113eb0ef07d57222e2de88770d020b925c5 && git rev-parse --short HEAD
cd assets && for z in embodiments objects; do [ -d $z ] || unzip -q $R/robotwin_dl/$z.zip; done; ls; cd ..
mkdir -p data_src && cd data_src && [ -d piper_clean_50 ] || unzip -q $R/robotwin_dl/dataset/handover_block/piper_clean_50.zip; ls; cd ..
[ -d venv ] || uv venv -q -p 3.10 venv
. venv/bin/activate
uv pip install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install -q numpy==1.26.4 opencv-python-headless==4.10.0.84 transforms3d==0.4.2 sapien==3.0.0b1 scipy==1.10.1 mplib==0.2.1 gymnasium==0.29.1 trimesh==4.4.3 open3d==0.18.0 imageio==2.34.2 "pydantic>=2.5" "PyYAML>=6" h5py toppra pillow matplotlib termcolor av moviepy "pyglet<2" setuptools wheel ninja
# warp-lang 1.19 sees no GPU under driver 570 / CUDA 12.8; sapien 3.0.0b1 needs pkg_resources
uv pip install -q warp-lang==1.8.1 "setuptools<70"
python ./scripts/update_embodiment_config_path.py
# Two single-arm PiPERs 0.6 m apart, as in the piper_clean_50 dataset
sed 's/^embodiment: .*/embodiment: [piper, piper, 0.6]/' env_cfg/task_config/demo_clean.yml > env_cfg/task_config/piper_clean.yml
SAPIEN_LOCATION=$(python -c "import sapien,os;print(os.path.dirname(sapien.__file__))")
sed -i -E "s/(\"r\")(\))( as)/\1, encoding=\"utf-8\") as/g" $SAPIEN_LOCATION/wrapper/urdf_loader.py
MPLIB_LOCATION=$(python -c "import mplib,os;print(os.path.dirname(mplib.__file__))")
sed -i -E "s/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g" $MPLIB_LOCATION/planner.py
cd envs && [ -d curobo ] || git clone -q --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git
cd curobo && TORCH_CUDA_ARCH_LIST="9.0" uv pip install -e . --no-build-isolation 2>&1 | tail -5
cd ../.. && python -c "import curobo, sapien, mplib; print(\"ROBOTWIN_ENV_OK\", sapien.__version__)"
