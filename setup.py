from setuptools import setup, find_packages

setup(
    name='BALinFit',
    version='0.5.0',
    description='Linear regression using MCMC with asymmetric uncertainties',
    author='Alessandro Peca',
    author_email='peca.alessandro@gmail.com',
    url='https://github.com/alessandropeca/BALinFit',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'numpy',
        'emcee>=3.0',
        'corner',
        'matplotlib',
        'scipy'
    ],
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Intended Audience :: Science/Research',
    ],
)