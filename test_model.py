
import sys
from pathlib import Path

import mujoco
import mujoco.viewer


root = Path(__file__).resolve().parent
model_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / "kinova_gen3" / "scene.xml"

model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)

mujoco.viewer.launch(model, data)
