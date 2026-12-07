# Autonomous AI Rust Detection and Inspection Using DJI RoboMaster EP Core

![Python 3.8](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)
![DJI RoboMaster SDK](https://img.shields.io/badge/DJI-RoboMaster_SDK-202020)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_vision-5C3EE8?logo=opencv&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU_inference-005CED?logo=onnx&logoColor=white)
![MobileNetV4](https://img.shields.io/badge/Model-MobileNetV4--Conv--Medium-20898C)

A robotics engineering project for autonomous visual corrosion inspection with the DJI RoboMaster EP Core. ToF range, IMU attitude, and chassis odometry guide wall alignment and maintain a nominal 30 cm standoff. A MobileNetV4 classifier runs on the host CPU and confirms rust severity as the robot scans sideways.

[Demonstration](#demonstration) ? [Technology stack](#technology-stack) ? [Setup](#setup-and-operation) ? [Wall following](#autonomous-inspection) ? [Model evaluation](#verified-evaluation)

## Demonstration

[![Animated preview of the DJI RoboMaster EP Core scanning a wall](docs/demo-preview.gif)](Video.mp4)

[Open the full demonstration video](Video.mp4) ? [Static thumbnail](docs/demo-thumbnail.jpg). The video shows the physical robot and its inspection overlay.

## Hardware and software

| Component | Role |
|---|---|
| DJI RoboMaster EP Core and Mecanum chassis | Forward correction, sideways scanning, and yaw adjustment |
| Robotic arm | Positions the camera for inspection at X = 91 mm, Y = 63 mm in the SDK arm coordinates |
| Front ToF sensor, slot 1 | Measures the distance along the sensor ray |
| Chassis attitude, odometry, and velocity | Supplies IMU yaw, pitch and roll, chassis position, and feedback for calibration stall detection |
| RGB LEDs and speaker | Signal confirmed rust classes |
| Windows host with DJI RoboMaster SDK | Runs motion control over the robot's direct Wi-Fi connection |
| OpenCV, Pillow, NumPy, and ONNX Runtime | Display the camera, prepare the ROI, and run inference on the CPU |

[main.py](main.py) drives the arm and chassis, processes feedback, and handles alerts. [test_model.py](test_model.py) provides the shared camera and inference pipeline and can also run as a stationary camera test. Motion control, inference, and alerts use separate workers so a model evaluation or beep does not occupy the control loop.

```mermaid
flowchart LR
    subgraph EP["DJI RoboMaster EP Core"]
        C["720p camera"]
        S["ToF, attitude, odometry, velocity"]
        M["Arm and Mecanum chassis"]
        A["RGB LEDs and speaker"]
    end
    subgraph HOST["Windows host | Direct Wi-Fi"]
        V["OpenCV preview and square ROI"]
        I["MobileNetV4-Conv-Medium / ONNX Runtime"]
        Q["8-of-10 vote and confidence"]
        W["Wall calibration and 20 Hz controller"]
        F["Alert worker"]
    end
    C --> V --> I --> Q
    Q --> V
    Q --> W
    S --> W
    W --> M
    W --> F --> A
    W --> V
```

## Technology Stack

| Technology | Role in the project |
|---|---|
| Visual Studio Code | Development environment |
| Python 3.8.9 | Application runtime on Windows x64 |
| DJI RoboMaster SDK 0.1.1.68 | Robot connection, camera stream, telemetry, motor commands, LEDs, and audio |
| OpenCV 5.1.0.95 | Live preview, ROI display, and BGR-to-RGB conversion |
| Pillow 10.4.0 | Bilinear resize and center crop for model input |
| NumPy 1.24.4 | Image tensors, normalization, and prediction scoring |
| ONNX Runtime 1.19.2 | Single-threaded CPU inference for the MobileNetV4-Conv-Medium model |

See [requirements.txt](requirements.txt) for the pinned runtime dependencies.

## Setup and operation

The verified environment is **Windows x64 with CPython 3.8.9**. The [DJI SDK distribution](https://pypi.org/project/robomaster/0.1.1.68/#files) supplies a Windows x64 wheel for CPython 3.8. Run these commands from the repository directory in PowerShell.

```powershell
py -3.8 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Set the EP Core to direct Wi-Fi (AP) mode, connect Windows to its network, and close other RoboMaster control apps. Run the stationary preview first. When ready for autonomous motion, place the robot on the floor facing the wall and clear its inspection lane.

```powershell
.\.venv\Scripts\python.exe -B .\test_model.py  # Stationary camera and classifier
.\.venv\Scripts\python.exe -B .\main.py        # Autonomous inspection
```

Press **Q** or **Ctrl+C** to stop. If the application requests recalibration, place the robot on the floor and press **Space**. Tune motion and calibration at the top of [main.py](main.py), and the ROI and confirmation settings at the top of [test_model.py](test_model.py).

## Autonomous inspection

```mermaid
flowchart TD
    A["Connect and start camera"] --> B["Position arm in bounded steps and wait for settling"]
    B --> C["Sweep from −30° to +30° relative to initial yaw"]
    C --> D["Choose the closest median ToF bin and face its measured yaw"]
    D --> E["Approach the 30 cm target"]
    E --> F["Scan sideways, reversing every 8 s of active travel"]
    F --> G{"Wall following error within bounds?"}
    G -->|No| H["Stop and wait for operator to press Space"]
    H --> C
    G -->|Yes| I{"New confirmed rust episode?"}
    I -->|No| F
    I -->|Yes| J["Ramp to zero, signal class, hold for 3 s"]
    J --> F
```

The robot initially moves to the negative sweep endpoint. On the sweep toward the positive endpoint, it records unique ToF samples paired with yaw measurements within **0.15 s**. It groups the samples into **5° bins**, takes the median distance in each bin, and selects the measured yaw whose distance is closest to the smallest bin median. For a flat wall, the ray near the wall normal has the shortest range. This gives an initial alignment estimate before the robot approaches the target.

### Wall normal and control equations

Let $r$ be the ToF range in meters, $\psi$ the measured yaw, and $(x,y)$ the chassis odometry position. For each synchronized measurement, the controller estimates a wall hit:

$$
\mathbf p=(x+r\cos\psi,\;y+r\sin\psi).
$$

It rotates hits into coordinates aligned with the current heading reference and fits normal position $n$ against lateral position $s$. With $m=\operatorname{cov}(s,n)/\operatorname{var}(s)$, the heading reference updates as:

$$
\psi_{\mathrm{ref}}\leftarrow\operatorname{wrap}\!\left(\psi_{\mathrm{ref}}-0.025\arctan m\right).
$$

The fit uses up to **4 s** of hits. It updates the reference only when they span at least **0.20 m** laterally and the root mean square residual is at most **0.015 m**. Angles are converted to radians for trigonometry and back to degrees for chassis commands.

During wall following, $r_f$ is the median of the latest five distinct ToF readings. Heading error $e_\psi$ wraps to $[-180^\circ,180^\circ)$. The controller projects range onto the estimated wall normal and subtracts the reference distance:

$$
e_\psi=\operatorname{wrap}(\psi_{\mathrm{ref}}-\psi),\qquad
e_d=r_f\cos(e_\psi)-0.30\,\mathrm m.
$$

Forward and yaw corrections before speed limits and deadbands are:

$$
v_x=0.60e_d,\qquad
\omega=1.20e_\psi-0.15\dot{\psi}_f.
$$

The controller estimates yaw rate from successive time-stamped attitudes, handles wraparound, and low-pass filters the result. The distance deadband is **0.002 m**. Turning is suppressed when both heading error and yaw rate are within **0.05°** and **0.2°/s**. Forward and yaw corrections are limited to **0.12 m/s** and **6°/s** during inspection. The nominal lateral command starts at **−0.07 m/s** (left) and alternates with **+0.07 m/s** (right).

All three axes use a rate limiter at **20 Hz**. Per tick, the command can change by at most $a_{\max}\min(\Delta t,1/20)$, with $a_{\max}$ set to **0.40 m/s²** for translation or **60°/s²** for rotation. The code checks camera and sensor freshness, calibration travel and rotation limits, tilt, and approach limits. It uses a **0.25 s** velocity watchdog and checks acknowledgement of explicit wheel stops.

## Rust classification

The deployed [ONNX model](rust_model.onnx) is **MobileNetV4-Conv-Medium**, fine-tuned from [timm ImageNet-1k weights](https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r224_in1k). The live path uses a square ROI sized to **35% of frame height**, horizontally centered and shifted **70 pixels down**. It converts BGR to RGB, resizes to 256 × 256 with bilinear interpolation, center-crops 224 × 224 pixels, and applies ImageNet normalization. ONNX Runtime runs on **one CPU thread** at a target of **5 inference frames per second**.

The robot acts when at least **8 of the latest 10 predictions** agree. The preview displays the confirmed class and the mean confidence of the votes supporting it. A continuous rust detection triggers one hold. A different confirmed class, or a confirmed No Rust interval followed by rust, can start a new episode.

| Confirmed class | LED | Response |
|---|---|---|
| No Rust | Green | Continue without a beep |
| Slight Rust | Yellow | Ramp to zero, beep once, and hold for 3 s |
| Heavy Rust | Red | Ramp to zero, beep three times, and hold for 3 s |

### Verified evaluation

The original image split contains **404 training, 93 validation, and 61 held-out test images**. Running the packaged ONNX model on the held-out images reproduced **55/61 correct (90.16% accuracy)** and **91.11% macro F1**. These are still-image results. The demonstration illustrates integrated operation under a specific setup.

| Actual class / Predicted class | No Rust | Slight Rust | Heavy Rust |
|---|---:|---:|---:|
| No Rust | 13 | 0 | 0 |
| Slight Rust | 0 | 27 | 4 |
| Heavy Rust | 0 | 2 | 15 |

Heavy Rust recall was **15/17 (88.24%)**. Heavy Rust precision was **15/19 (78.95%)**. The research dataset and rename logs are excluded from this repository.

## Repository assets

| File | Size | Distribution |
|---|---:|---|
| [rust_model.onnx](rust_model.onnx) | 32.10 MiB | Standard Git push |
| [Video.mp4](Video.mp4) | 11.11 MiB | Standard Git push |
| [docs/demo-preview.gif](docs/demo-preview.gif) | 1.51 MiB | Short looping excerpt from the demonstration |
| [docs/demo-thumbnail.jpg](docs/demo-thumbnail.jpg) | Small JPEG | Frame extracted from the original video |

GitHub's standard Git threshold is 100 MiB per file, with warnings above 50 MiB. The model exceeds the 25 MiB browser upload limit, so use Git for a future upload. [GitHub file size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

## Author

**[Fahad Alajmi](https://github.com/faajmid)** ? Robotics engineering project.
