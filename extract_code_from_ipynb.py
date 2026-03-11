import json
import sys

notebook_path = "Brain Tumor Detection.ipynb"
output_path = "cnn_brain_tumor_classifier.py"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

with open(output_path, "w", encoding="utf-8") as f:
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            # Comment out magic commands
            lines = source.split("\n")
            processed_lines = []
            for line in lines:
                if line.strip().startswith("!") or line.strip().startswith("%"):
                    processed_lines.append(f"# {line}")
                else:
                    processed_lines.append(line)
            
            f.write("\n".join(processed_lines))
            f.write("\n\n")

print(f"Extracted code to {output_path}")
