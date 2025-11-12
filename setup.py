from setuptools import setup, find_packages

setup(
    name="transformer-nmt",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Transformer Neural Machine Translation from Scratch",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/transformer-nmt",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=open("requirements.txt").read().splitlines(),
)