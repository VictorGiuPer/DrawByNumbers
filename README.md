# DrawByNumbers

Turns any photo into a paint-by-numbers template: a reduced colour palette, clean regions to paint, borders and a number in each region.

## How it works

1. **Load:** normalise the image to RGB and resize it.
2. **Reduce colours:** custom k-means clustering down to a fixed palette (24 colours by default).
3. **Build facets:** group pixels into connected regions and merge regions that are too small to paint.
4. **Borders and labels:** draw region outlines and place each colour's number inside its region.

The pipeline is in `src/` (`image_processing_2/` holds the current version). A Flask front end in `ui/` is a work in progress.

## Run

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/main.py path/to/photo.jpg
```

Each stage opens a preview window so the palette and region pruning can be tuned interactively.

Stack: Python, OpenCV, scikit-learn, NumPy, Flask.
