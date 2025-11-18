import os
import sys
import cv2
import numpy as np
import subprocess
from pathlib import Path
from PIL import Image
import shutil

from tqdm import tqdm

def run_openface(filepath):
	subprocess.run([
		"/home/openface-build/build/bin/FeatureExtraction",
		"-f", str(filepath),
		"-out_dir", "/root/openface",
		"-aligned"
	], check=True)


def load_aligned_faces(aligned_dir):
	faces = []
	for img_path in aligned_dir.glob("*.bmp"):
		img = Image.open(img_path).resize((112, 112))
		arr = np.array(img)
		faces.append(arr)
	return np.stack(faces)


if __name__=="__main__":
	args = sys.argv[1:]
	data_root_dir = Path(args[0])
	video_ext = args[1]
	failed_files = []
	for video in tqdm(data_root_dir.glob("**/*." + video_ext)):
		base_name = video.stem
		save_path = video.parent / (base_name + ".npy")
		if save_path.exists():
			continue
		try:
			run_openface(video)
			aligned_out = Path("/root/openface/" + base_name + "_aligned")
			aligned_faces = load_aligned_faces(aligned_out)
			np.save(save_path, aligned_faces)
		
			# cleanup
			for f in Path("/root/openface").glob(f"{base_name}*"):
				if f.is_file():
					f.unlink()
				elif f.is_dir():
					shutil.rmtree(f)
		except Exception as e:
			failed_files.append(str(video))

	print(f"{failed_files}=")