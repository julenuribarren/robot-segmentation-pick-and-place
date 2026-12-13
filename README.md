# Probando GrabCut en una simulación de pick-and-place

El UR5e busca placas de 60 × 42 mm, con un agujero centrado de 16 mm y 24 mm de alto. La cámara RGB-D localiza las piezas de la mesa y aporta la profundidad. GrabCut refina la máscara. El script compara el contorno en milímetros con `plate.dxf` y la altura con la cota configurada.

## Preparación

En Windows, desde la carpeta del proyecto, asegúrate de tener Python 3.12 y `uv`. El UR5e de MuJoCo Menagerie debe estar en una carpeta vecina. Si ya la tienes con el modelo, puedes reutilizarla. La revisión probada es `526cc497b73413ecd990200b926be9357c6e6b26`.

```powershell
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git ..\mujoco_menagerie
git -C ..\mujoco_menagerie sparse-checkout set universal_robots_ur5e
git -C ..\mujoco_menagerie checkout 526cc497b73413ecd990200b926be9357c6e6b26
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe -r .\requirements.txt
```

## Ejecutar

```powershell
.\.venv\Scripts\python.exe .\pick_by_shape.py
```

La escena contiene dos placas válidas con colores y giros distintos, y tres que fallan por altura, diámetro del agujero o ausencia de agujero. El brazo recoge las dos válidas y las deja en destinos separados. Los resultados se guardan en `outputs/cad/`: vista cenital anotada, máscara, animación y medidas por pieza. Si falta `plate.dxf`, el script lo genera. Su lector admite la vista superior de una placa rectangular con un círculo centrado, en milímetros. La altura nominal está en `HEIGHT_MM`.

La opción `--without-target` comprueba que el brazo no se mueve cuando ninguna pieza coincide y guarda su diagnóstico en `outputs/cad-no-target/`. La cámara y el acople de la ventosa son simulados.
