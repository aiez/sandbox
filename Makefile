# vim: ts=2 sw=2 sts=2 et :
SHELL := /bin/bash

zhi: l2.png ## regenerate l2.png on compas
	@echo "regenerated l2.png"

l2.png: thesis.py pick.py fft1.py compas.csv
	@python3 -B thesis.py compas
