# vim: ts=2 sw=2 sts=2 et :
# knobs only; generic targets (help doctor check push hist sh vi mux pdf)
# live in $(KONFIG)/Makefile
KONFIG ?= ../konfig

APP     := sand-box
MAIN    := thesis.py
EXT     := py
LANG    := python
COMMENT := \#
LINT     = ruff check *.py
TOOLS   := python3:run ruff:check
PKG     := python3 ruff gawk a2ps ghostscript neovim tmux

# loud failure if konfig not cloned (include resolves at parse time)
$(KONFIG)/Makefile:
	@test -f $@ || { echo "missing konfig: git clone https://github.com/aiez/konfig $(KONFIG)"; exit 1; }
include $(KONFIG)/Makefile

## sand-box-specific -------------------------------------------

zhi: l2.png ## regenerate l2.png on compas
	@echo "regenerated l2.png"

l2.png: thesis.py pick.py fft1.py compas.csv ## thesis.py on compas -> l2.png
	@python3 -B thesis.py compas

MOOT ?= /Users/timm/gits/moot/optimize
JOBS ?= 8
OUT  := $(HOME)/tmp/sand-box_de2.txt

$(OUT): de2.py ## run de2 over all moot csvs -> $(OUT)
	@mkdir -p $(dir $@)
	@find $(MOOT) -name "*.csv" | \
	  xargs -P$(JOBS) -n1 -I{} python3 -B de2.py -f {} --de > $@
	@echo "wrote $@ ($$(wc -l < $@) lines)"

trees: tree.py ## min-var tree on a 50-row sample of every optimiz csv
	@for f in ../optimiz/*.csv; do \
	  echo "==== $$f ===="; \
	  PYTHONPATH=../nuff python3 -B tree.py "$$f" || echo "FAIL $$f"; \
	done

OPT  ?= ../optimiz
FAR  := $(HOME)/tmp/far.txt
ACQ  := $(HOME)/tmp/acq20.txt

$(FAR): far.py ## far hold-out win over all optimiz (xargs -P)
	@mkdir -p $(dir $@)
	@ls $(OPT)/*.csv | PYTHONPATH=../nuff xargs -P$(JOBS) -n1 -I{} \
	  python3 -B far.py -file {} | sort -k2 > $@
	@echo "wrote $@ ($$(wc -l < $@) rows)"

$(ACQ): ## ezr acquire20 win over all optimiz (xargs -P)
	@mkdir -p $(dir $@)
	@ls $(OPT)/*.csv | xargs -P$(JOBS) -n1 -I{} \
	  python3 -B ../ezr/cli.py --acquire20 {} 2>/dev/null | sort -k2 > $@
	@echo "wrote $@ ($$(wc -l < $@) rows)"

cmp: $(FAR) $(ACQ) ## compare far vs ezr acquire20, per-dataset + mean
	@join -1 2 -2 2 $(FAR) $(ACQ) | \
	  gawk '{printf "%-42s far=%3s ezr=%3s\n",$$1,$$2,$$3; f+=$$2; e+=$$3; n++} \
	        END{printf "\nMEAN  far=%.1f  ezr=%.1f  (n=%d)\n",f/n,e/n,n}'

N    ?= 40000
bc-%: gen.py far.py ## heatmap (KIND=far|ezr|dfan|full|d4|deep|growkeep)
	@seq 0 7 | PYTHONPATH=../nuff xargs -P$(JOBS) -I% \
	  python3 -B gen.py trials $* $$(( $(N) / 8 )) % > /tmp/gen_$*.txt
	@PYTHONPATH=../nuff python3 -B gen.py plot $* < /tmp/gen_$*.txt

far_ezr.csv: gen.py far.py ## far vs ezr per-dataset (xargs -P)
	@ls ../optimiz/*.csv | PYTHONPATH=../nuff xargs -P$(JOBS) -n1 -I{} \
	  python3 -B gen.py csv1 {} | PYTHONPATH=../nuff python3 -B gen.py csvjoin
