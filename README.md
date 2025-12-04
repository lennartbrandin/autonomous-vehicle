# Project Setup & Workflow

## 🚀 Quick Start (Cross-Platform)

1. **Clone the repository**:
   ```bash
   git clone git@gitlab.utc.fr:sy27/a2025/internationale/sy27.git
   ```
2. **Open in VS Code**:
   - Open the cloned folder in VS Code.
   - When prompted, click **"Reopen in Container"**.
   - _Note_: This automatically installs all system dependencies (ROS 2, tools, etc.).
3. Install python dependencies (Currently there are basically no extras)
   - Inside devcontainer shell run `uv sync`
4. Retrieve bags using [DVC](https://dvc.org/)
   - Inside the devcontainer shell run `uvx dvc[s3] pull`
     or just specific files `uvx dvc[s3] pull bags/sy27_distracted.dvc`
     (The relevant part is using dvc with s3 extension to pull all remote storage files)

> **Note:** GUI applications work out-of-the-box on Linux. On Windows/Mac, they may not work in the devcontainer

## 📋 Prerequisites

- [VS Code](https://code.visualstudio.com/)
- [Docker](https://www.docker.com/) (or [Docker Desktop](https://www.docker.com/products/docker-desktop/) on Windows/Mac)
- [Dev Containers Extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)

## 🌿 Git Workflow

We use a simple branch naming convention to keep things organized.

1. **Create a new branch**:

   ```bash
   git checkout -b <yourname>/feat/<what_you_are_doing>
   # Example: git checkout -b lennart/feat/camera_driver
   ```

2. **Push your changes**:
   ```bash
   git push -u origin <yourname>/feat/<what_you_are_doing>
   ```

For more detailed documentation, please check the `docs/` folder:

- [Git Tutorial](docs/git_tutorial.md)
- [ROS Tutorial](docs/ros_tutorial.md)
