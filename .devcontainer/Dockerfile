FROM osrf/ros:jazzy-desktop-full AS base
ARG USERNAME=ros
ARG USER_UID=1000
ARG USER_GID=$USER_UID

RUN if id -u $USER_UID ; then userdel `id -un $USER_UID` ; fi

# Create the user
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME \
    #
    # [Optional] Add sudo support. Omit if you don't need to install software after connecting.
    && apt-get update \
    && apt-get install -y sudo \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME

# Deps
RUN apt-get update && apt-get upgrade -y
RUN apt-get install -y python3-pip
RUN apt update && apt install -y wget fish eza
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# SY27 deps
RUN wget --no-check-certificate -O /etc/apt/keyrings/hdsvehint.gpg https://vehint.hds.utc.fr/hdsvehint.gpg && \
    wget --no-check-certificate -O /jazzy.yaml https://vehint.hds.utc.fr/rosdep/jazzy.yaml && \
    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/hdsvehint.gpg] https://vehint.hds.utc.fr/rosdep/ noble main" > /etc/apt/sources.list.d/hds.list && \
    echo "yaml file:///jazzy.yaml" > /etc/ros/rosdep/sources.list.d/30-hdsbase.list && \
    printf 'Acquire::https::vehint.hds.utc.fr::Verify-Peer "false";\nAcquire::https::vehint.hds.utc.fr::Verify-Host "false";\n' > /etc/apt/apt.conf.d/broken-vehint-certificate

RUN apt update
RUN apt install -y ros-jazzy-foxglove-bridge
RUN apt install -y ros-jazzy-novatel-oem7-msgs ros-jazzy-can-zoe-interfaces
RUN apt install -y ros-jazzy-grid-map-msgs

USER $USERNAME
RUN rosdep update

# QOL & Autosource ros entrypoint
ENV SHELL /usr/bin/fish
COPY --chown=1000:1000 .devcontainer/config.fish /home/$USERNAME/.config/fish/config.fish

# [Optional] Set the default user. Omit if you want to keep the default as root.
CMD ["/bin/fish"]
