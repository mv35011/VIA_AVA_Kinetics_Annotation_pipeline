you will get corrupted torch or numpy after installation so run these

pip uninstall numpy opencv-python torch torchvision torchaudio

pip install "opencv-python<4.10" 

pip install "numpy<2.0"

pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 torchaudio==2.2.2+cu118 --index-url https://download.pytorch.org/whl/cu118


