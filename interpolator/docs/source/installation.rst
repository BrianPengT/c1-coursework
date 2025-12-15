Installation and Running
========================

With Docker
-----------

Ensure that Docker and Docker Compose are installed on your system. Then, from the root directory of the project, run:

.. code-block:: bash

    docker-compose up --build -d

Without Docker (quick start)
----------------------------

Ensure that the file ``start.sh`` is executable, then run:

.. code-block:: bash

    ./start.sh

Without Docker (manual setup)
-----------------------------

Backend:

.. code-block:: bash

    cd backend
    python -m venv venv
    source venv/bin/activate
    pip install -e .
    uvicorn main:app --reload --port 8000

Frontend:

.. code-block:: bash

    cd frontend
    npm install
    npm run dev

Access
------

After starting the services, access the following URLs in your web browser:
   - Frontend: http://localhost:3000
   - Backend: http://localhost:8000
   - Backend Docs: http://localhost:8000/docs