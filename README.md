# ML Module Recruitment Task: Vision Model Robustness Analysis
### 4i LABS — Remotely Operated Vehicle (ROV) Robotic Perception System

This repository contains the simulation environment, diagnostics pipeline, and comprehensive analytical reports developed for the ML Module Recruitment Task. The project focuses on assessing and enhancing the robustness of pre-trained deep learning vision models (ResNet18 and MobileNetV2) when subjected to simulated marine environmental degradations.

---

## 📁 Repository Structure

Based on the environment workspace, the project files are organized as follows:

```text
4I/
├── input_images/               # Directory containing raw, high-resolution test images
├── output_images/              # Generated images showcasing simulated environmental degradations
├── AIML-Track.pdf              # Official task guidelines and prompt requirements
├── aquarium.jpg                # Source test image asset ("aquarium")
├── imagenet_classes.txt        # Full mapping index of ImageNet class IDs to labels
├── test_colorshift.jpg         # Intermediate diagnostic output under Depth Color Shift
├── test_noise.jpg              # Intermediate diagnostic output under Sensor Noise
├── test_turbid.jpg             # Intermediate diagnostic output under Turbidity/Haze
├── vision_robustness_report.pdf # Generated engineering report evaluating robustness & edge suitability
├── vision_test.ipynb           # Interactive Jupyter Notebook used for prototyping degradation algorithms
└── vision_test.py              # Completed production-ready Python script running diagnostic loops
```

---

## 🛠️ Project Objective & Mission

During real-world oceanic deployments, standard vision models that achieve peak accuracy on clean benchmark data frequently undergo catastrophic degradation. This system implements realistic optical and sensor artifacts typical of underwater ROV operations using OpenCV and NumPy to evaluate classification resilience and inference latency.

### Implemented Degradations
1. **Turbidity / Haze:** Simulates murky, particulate-heavy water by applying a localized visual blur and low-contrast fog overlay.
2. **Depth Color Shift:** Simulates the physics of light attenuation in deep water (where red light spectrums are absorbed rapidly) by dramatically dampening the image's red channel.
3. **Sensor Noise:** Simulates digital gain artifacts and low-light sensor constraints by injecting Gaussian distributed noise across the multi-channel image array.
4. **Performance Telemetry:** Modifies the forward-pass execution loop to extract deterministic latency measurements (in milliseconds) per inference cycle.

---

## 🚀 Execution & Quick Start

To execute the core vision diagnostics pipeline and generate full robustness profiles across all input assets, run the production script:

```bash
python vision_test.py
```

### Script Workflow:
* Scans all images within `input_images/`.
* Loops sequentially through every degradation condition (Baseline, Turbidity, Color Shift, Sensor Noise).
* Records predicted ImageNet classes, top-1 confidence probabilities, and architectural latency profiles.
* Benchmarks standard **ResNet18** against a lightweight **MobileNetV2** backbone for edge viability.
* Saves processed visuals directly to the `output_images/` directory.

---

## 📊 Summary of Findings

* **Confidence Degradation:** Model confidence shows a substantial drop under **Turbidity** and **Sensor Noise** conditions, with top-1 probabilities occasionally collapsing down to ~37.1% due to the corruption of fine-grained spatial textures and boundary edges.
* **Semantic Fragility:** **Color Shifts** trigger complete misclassifications on objects where color is an essential distinguishing feature (e.g., misidentifying an *eel* as a *green mamba* when the red channel is attenuated).
* **Real-Time Edge Suitability:** ResNet18 exhibits an inference latency of **9–29 ms**, rendering it capable of achieving a 30 FPS real-time threshold (&lt;33.33 ms). However, when factoring in camera I/O, image parsing, and vehicle control loops, upgrading to **MobileNetV2** or deploying dedicated edge accelerators (such as Google Coral TPUs, NVIDIA Jetson modules, or FPGAs) is required to ensure a zero-frame-drop guarantee.

---

## 👥 Author

* **Candidate:** Yash Tamboli 
* **Roll No.:** 250121066


