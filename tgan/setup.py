from setuptools import setup, find_packages
import os

readme = ''
history = ''

if os.path.exists('README.md'):
    with open('README.md', encoding='utf-8') as readme_file:
        readme = readme_file.read()

if os.path.exists('HISTORY.md'):
    with open('HISTORY.md', encoding='utf-8') as history_file:
        history = history_file.read()

install_requires = [
    'numpy>=2.0.0,<3.0',
    'pandas>=2.2.0',
    'scikit-learn>=1.4.0',
    'tensorflow>=2.16.0',
    'scipy>=1.14.0',
    'matplotlib>=3.8.0',
]

extras_require = {
    'dev': [
        'pytest>=8.0.0',
        'pytest-cov>=4.1.0',
        'pytest-xdist>=3.5.0',
        'black>=24.0.0',
        'isort>=5.13.0',
        'flake8>=7.0.0',
        'mypy>=1.10.0',
        'sphinx>=7.2.0',
        'sphinx-rtd-theme>=2.0.0',
    ],
    'test': [
        'pytest>=8.0.0',
        'pytest-cov>=4.1.0',
    ],
}

setup(
    name='STTGAN',
    version='0.0.0-dev',
    author="Rafael Costa",
    author_email='racosta@inf.ufsm.br',
    description="Generative adversarial semi-supervised training for synthesizing tabular data",
    long_description=readme + '\n\n' + history,
    long_description_content_type='text/markdown',
    url='https://github.com/***',
    license="MIT license",

    packages=find_packages(include=['sttgan', 'sttgan.*']),
    include_package_data=True,

    python_requires='>=3.8,<4.0',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Natural Language :: English',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
    keywords='sttgan generative adversarial network tabular data synthesis',

    install_requires=install_requires,
    extras_require=extras_require,

    entry_points={
        'console_scripts': [
            'tgan=tgan.cli:main'
        ]
    },

    zip_safe=False,
    project_urls={
        'Bug Reports': 'https://github.com',
    },
)
