"""Produces a synthetic adapter fixture, not real recognition weights."""
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper
raw=np.zeros((1,3549,85),np.float32)
raw[0,0,:5]=[25,15,3.15,3.0,.9];raw[0,0,5]=.9
node=H.make_node("Constant",[],["out"],value=numpy_helper.from_array(raw,name="fixed_boxes"))
graph=H.make_graph([node],"SYNTHETIC_NOT_DETECTION",[H.make_tensor_value_info("pixels",T.FLOAT,[1,3,416,416])],[H.make_tensor_value_info("out",T.FLOAT,[1,3549,85])])
onnx.save(H.make_model(graph,opset_imports=[H.make_opsetid("",13)],ir_version=8),Path(sys.argv[1]))
