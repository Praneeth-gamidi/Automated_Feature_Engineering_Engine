from setuptools import setup, find_packages

setup(
    name="automated-feature-engineering-engine",
    version="0.1.0",
    description="Automated Feature Engineering Engine for tabular data using Featuretools and scikit-learn",
    author="G.N.V.D. Praneeth",
    packages=find_packages(),
    install_requires=[
        "pandas",
        "numpy",
        "scikit-learn",
        "featuretools"
    ],
    python_requires=">=3.8",
)
