function bash_source
    exec bash -c "source $argv[1]; exec fish"
end

# Use fish's built-in `status is-interactive` for conditional sourcing.
if status is-interactive
    if type -q eza
        alias l 'eza -lah --group-directories-first --icons=auto'
        alias lt 'eza --tree --level=2 --long --icons --git'
    end

    if test -e /ros_entrypoint.sh # ROS is installed
        if test ! $ROS_VERSION # ROS is not sourced
            bash_source /ros_entrypoint.sh
        end
        # string match -q "$TERM_PROGRAM" vscode
        # and . (code --locate-shell-integration-path fish)
        register-python-argcomplete --shell fish ros2 | source
        alias bs 'colcon build --symlink-install && bash_source install/setup.bash'
    end
end

