# a6000 enhancer

for my a6000 photos coming soon

## what this is

little app i made to process sony a6000 raw files before lightroom

## stuff it does

- reads `.ARW` raw files from the a6000
- fixes exposure, shadows, colors — basic develop stuff
- denoise when iso is high
- presets like ethereal glow, golden hour, film look
- exports 16-bit tiff so lightroom has more to work with

## run it

```bash
pip install -r requirements.txt
pip install -e .
a6000-enhancer --gui
```

or cli:

```bash
a6000-enhancer process ./photos -p ethereal_glow
```
\n\n---\n\n**Author:** [Dhruv Hegde](https://github.com/DDVHegde100) · CS @ University of Michigan\n
**License:** [MIT](LICENSE)
