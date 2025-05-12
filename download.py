from roboflow import Roboflow

rf = Roboflow(api_key="LPBoQk8BkTKtnNQnaEl9")
project = rf.workspace("vbatecan").project("fruit-ripe-detection")
version = project.version(6)
dataset = version.download("yolov11")
