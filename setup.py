from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name='gaia2d',
    version='0.5.0',
    description="Reconstruct 2D sky scenes from Gaia's 1D scans.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(include=['gaia2d', 'gaia2d.*']),
    package_data={
        'gaia2d.instrument': [
            'reference/*.csv',
            'reference/*.json',
            'reference/rowell2021_fig4/*',
        ],
        'gaia2d.detection': ['null_maxima.npz'],
        'gaia2d.instrument.dr4_lsf': [
            'data/*',
            'LICENSE-software.txt',
            'PROVENANCE.json',
        ],
    },
    url="https://github.com/leobetancourt/gaia2d",
    author="Leo Betancourt",
    author_email="leo.kbet@gmail.com",
    license="MIT",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Astronomy",
    ],
    install_requires=[
        'click>=8',
        'numpy>=1.26,<3',
        'scipy>=1.13',
        'astropy>=6',
        'matplotlib>=3.9',
        'astroquery>=0.4.11',
        'shapely>=2',
        'epoch-image-visualiser @ git+https://gitlab.com/icc-ub/gaia/gaiadr4_epochimages.git@0ee8960b678578943a661149e1da552891c94aaa',
    ],
    python_requires=">=3.9",
    entry_points={
        'console_scripts': [
            'gaia2d=gaia2d.cli:cli'
        ]
    }
)
