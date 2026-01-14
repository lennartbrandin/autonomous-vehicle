from setuptools import find_packages, setup

package_name = "preprocessing"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools", "scikit-learn"],
    zip_safe=True,
    maintainer="lennart",
    maintainer_email="git@lennartbrandin.com",
    description="TODO: Package description",
    license="TODO: License declaration",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "truncate_zone_node = preprocessing.truncate_zone:main",
        ],
    },
)
