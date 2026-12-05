IMAGE := voiceguard

.PHONY: build run test bench lint clean run-local test-local bench-local

build:
	docker build -t $(IMAGE) .

run: build
	docker run --rm --network none -v "$(CURDIR)/output:/app/output" $(IMAGE)

test: build
	docker run --rm --network none $(IMAGE) sh -c "python -m compileall -q src tests && pytest -q"

bench: build
	docker run --rm --network none -v "$(CURDIR)/output:/app/output" $(IMAGE) python -m voiceguard.cli bench

lint:
	python -m compileall -q src tests

run-local:
	python -c "import os, subprocess, sys; env=dict(os.environ, PYTHONPATH='src'); sys.exit(subprocess.call([sys.executable, '-m', 'voiceguard.cli', 'demo'], env=env))"

test-local:
	python -c "import os, subprocess, sys; env=dict(os.environ, PYTHONPATH='src'); sys.exit(subprocess.call([sys.executable, '-m', 'compileall', '-q', 'src', 'tests']) or subprocess.call([sys.executable, '-m', 'pytest', '-q'], env=env))"

bench-local:
	python -c "import os, subprocess, sys; env=dict(os.environ, PYTHONPATH='src'); sys.exit(subprocess.call([sys.executable, '-m', 'voiceguard.cli', 'bench'], env=env))"

clean:
	python -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('artifacts','output','.pytest_cache','.hypothesis')]"
