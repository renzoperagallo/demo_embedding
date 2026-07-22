VENV_DIR := venv
PYTHON := $(VENV_DIR)/bin/python3
PIP := $(VENV_DIR)/bin/pip

.DEFAULT_GOAL := help

.PHONY: help install clean run run-batch resume status convert clean-batch list-models

help: ## Muestra ayuda
	@echo "Uso:"
	@echo "  make install          - Instala dependencias en entorno virtual"
	@echo "  make list-models      - Lista modelos disponibles"
	@echo ""
	@echo "  Script original (CSV/XLSX):"
	@echo "  make run MODEL=<modelo> INPUT=<csv> OUTPUT=<parquet> [DEVICE=auto] [BATCH=64] [TRUNCATE_DIM=...] [TASK=...] [PROMPT_NAME=...]"
	@echo ""
	@echo "  Batch processing (Parquet):"
	@echo "  make convert INPUT=<csv>               - Convierte CSV a Parquet"
	@echo "  make run-batch MODEL=<modelo> INPUT=<parquet> [LOT=1000] [DEVICE=auto] [RETRIES=5] [TRUNCATE_DIM=...]"
	@echo "  make resume  MODEL=<modelo> INPUT=<parquet> - Reanuda desde checkpoint"
	@echo "  make status  INPUT=<parquet>           - Muestra estado actual"
	@echo "  make clean-batch INPUT=<parquet>       - Limpia archivos de batch"
	@echo ""
	@echo "Modelos disponibles: jina-v2-es | granite-311m | granite-97m | jina-v5-small"
	@echo ""
	@echo "Ejemplos:"
	@echo "  make run MODEL=jina-v2-es INPUT=data.csv OUTPUT=build/out.parquet"
	@echo "  make run MODEL=granite-311m INPUT=data.csv OUTPUT=build/out.parquet TRUNCATE_DIM=384"
	@echo "  make run MODEL=jina-v5-small INPUT=data.csv OUTPUT=build/out.parquet TASK=retrieval PROMPT_NAME=document"
	@echo "  make run-batch MODEL=granite-97m INPUT=data.parquet"

list-models: ## Lista modelos disponibles
	$(PYTHON) -c "from models import list_models_with_descriptions; print('\n'.join(list_models_with_descriptions()))"

install: $(VENV_DIR)/bin/activate ## Instala dependencias

$(VENV_DIR)/bin/activate: scripts/requirements.txt
	@echo "=== Creando entorno virtual ==="
	python3 -m venv $(VENV_DIR)
	@echo "=== Instalando dependencias ==="
	$(PIP) install --upgrade pip --quiet
	$(PIP) install -r scripts/requirements.txt --quiet
	@echo "=== Instalacion completa ==="

run: install ## Ejecuta embedding (script original)
ifndef MODEL
	$(error MODEL no definido. Usa: make run MODEL=jina-v2-es INPUT=data.csv OUTPUT=build/out.parquet)
endif
ifndef INPUT
	$(error INPUT no definido)
endif
ifndef OUTPUT
	$(error OUTPUT no definido)
endif
	$(PYTHON) scripts/embed.py \
		--model $(MODEL) \
		--input $(INPUT) \
		--output $(OUTPUT) \
		--device $(or $(DEVICE),auto) \
		--batch-size $(or $(BATCH),64) \
		$(if $(TRUNCATE_DIM),--truncate-dim $(TRUNCATE_DIM),) \
		$(if $(TASK),--task $(TASK),) \
		$(if $(PROMPT_NAME),--prompt-name $(PROMPT_NAME),)

convert: install ## Convierte CSV a Parquet
ifndef INPUT
	$(error INPUT no definido. Usa: make convert INPUT=data/archivo.csv)
endif
	$(PYTHON) scripts/convert_to_parquet.py \
		--input $(INPUT) \
		--output $(INPUT:.csv=.parquet)

run-batch: install ## Ejecuta procesamiento por lotes
ifndef MODEL
	$(error MODEL no definido. Usa: make run-batch MODEL=jina-v2-es INPUT=data.parquet)
endif
ifndef INPUT
	$(error INPUT no definido)
endif
	$(PYTHON) scripts/embed_batch.py \
		--model $(MODEL) \
		--input $(INPUT) \
		--lot-size $(or $(LOT),1000) \
		--inference-batch $(or $(BATCH),64) \
		--device $(or $(DEVICE),auto) \
		--max-retries $(or $(RETRIES),5) \
		$(if $(TRUNCATE_DIM),--truncate-dim $(TRUNCATE_DIM),) \
		$(if $(TASK),--task $(TASK),) \
		$(if $(PROMPT_NAME),--prompt-name $(PROMPT_NAME),)

resume: install ## Reanuda procesamiento desde checkpoint
ifndef MODEL
	$(error MODEL no definido. Usa: make resume MODEL=jina-v2-es INPUT=data.parquet)
endif
ifndef INPUT
	$(error INPUT no definido)
endif
	$(PYTHON) scripts/embed_batch.py \
		--model $(MODEL) \
		--input $(INPUT) \
		--resume \
		--lot-size $(or $(LOT),1000) \
		--inference-batch $(or $(BATCH),64) \
		--device $(or $(DEVICE),auto) \
		--max-retries $(or $(RETRIES),5) \
		$(if $(TRUNCATE_DIM),--truncate-dim $(TRUNCATE_DIM),) \
		$(if $(TASK),--task $(TASK),) \
		$(if $(PROMPT_NAME),--prompt-name $(PROMPT_NAME),)

status: ## Muestra estado del procesamiento
ifndef INPUT
	$(error INPUT no definido. Usa: make status INPUT=data/archivo.parquet)
endif
	@INPUT_NAME=$$(basename $(INPUT) .parquet); \
	CHECKPOINT="build/$$INPUT_NAME/checkpoint.json"; \
	if [ -f "$$CHECKPOINT" ]; then \
		echo "=== Estado del procesamiento ==="; \
		cat "$$CHECKPOINT" | python3 -m json.tool; \
	else \
		echo "No se encontro checkpoint para $(INPUT)"; \
	fi

clean: ## Elimina entorno virtual y build
	rm -rf $(VENV_DIR)
	rm -rf build/*

clean-batch: ## Limpia archivos de batch processing
ifndef INPUT
	$(error INPUT no definido. Usa: make clean-batch INPUT=data/archivo.parquet)
endif
	@INPUT_NAME=$$(basename $(INPUT) .parquet); \
	rm -rf "build/$$INPUT_NAME"
	@echo "Limpieza completada: build/$$INPUT_NAME"
