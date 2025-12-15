#!/bin/bash

# Ensure that pandoc is installed and available in your PATH
if ! command -v pandoc &> /dev/null
then
    echo "pandoc could not be found, please install it to build the documentation."
    exit 1
fi

cd backend
[[ -d venv ]] || python3 -m venv venv
source venv/bin/activate
pip install -q -e .

cd ..
cd docs
pip install -q -r requirements.txt
make clean
make html