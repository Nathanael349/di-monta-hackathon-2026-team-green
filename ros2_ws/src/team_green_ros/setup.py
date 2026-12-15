from glob import glob

from setuptools import setup

PKG = "team_green_ros"

setup(
    name=PKG,
    version="0.1.0",
    packages=[PKG],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PKG}"]),
        (f"share/{PKG}", ["package.xml"]),
        (f"share/{PKG}/launch", glob("launch/*.py")),
        (f"share/{PKG}/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            f"hw_bridge = {PKG}.hw_bridge:main",
            f"door_task = {PKG}.door_task:main",
            f"knob_task = {PKG}.knob_task:main",
            f"fit_view = {PKG}.fit_view:main",
            f"d455_view = {PKG}.d455_view:main",
            f"knob_workflow = {PKG}.knob_workflow:main",
            f"plane_view = {PKG}.plane_view:main",
            f"capture_view = {PKG}.capture_view:main",
        ]
    },
)
