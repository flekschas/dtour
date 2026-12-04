# Changelog

## Next

### webapp

- feat: add a "See Slides" button after the intro video button on the home page that opens [slides.dtour.dev](https://slides.dtour.dev/) in a new tab, and shorten "Watch Intro Video" to "Watch Intro"
- fix: the landing page fits on phones. The logo is smaller and closer to the top, the upload icon is hidden, and the intro video button reads "Intro", so the content no longer runs into the footer. The footer is now part of the layout instead of floating over it, so it can't overlap the content
- fix: center the landing page footer on iOS Safari and let it wrap on narrow screens
- fix: on iOS Safari, the landing content starts right below the logo instead of leaving a gap, since its offset is now based on the visible viewport height rather than CSS `vh`
- fix: when the landing content is taller than the screen, the logo scrolls with it instead of staying fixed on top of it, and the intro/slides/marimo/MCP buttons wrap instead of overflowing on phones
- chore: on small screens, the home page buttons read "Slides", "Marimo", and "MCP" instead of "See Slides", "Use in Marimo", and "Install MCP"

## v0.5.3

### scatter

- fix: string columns with more labels than there are distinct category colors (263), like IDs, no longer color points. They still show in tooltips, and loading skips sorting their labels
- fix: loading data with many distinct string values is much faster, e.g., parsing a 3M-row file with an ID column takes ~3s instead of ~63s
- fix: categorical colors beyond the first seven use 256 dark Glasbey colors in the light theme and 256 light ones in the dark theme, matching jupyter-scatter. Before, the light theme used light colors and the dark theme repeated 64 colors

### python

- fix: `build_color_map` uses the same 256-color Glasbey palettes as the scatter engine for each theme

## v0.5.2

### webapp

- fix: show a spinner over the shown data while other data loads, e.g. after picking another example, instead of leaving the old data interactive and then showing a blank page until the new data renders
- docs: add a "Use in Marimo" link next to the intro video that opens a molab notebook showing dtour in a marimo analysis

### python

- fix: changing the widget's `height` from Python now resizes a widget that is already displayed, instead of waiting for something else to make it redraw

## v0.5.1

### python

- fix: the MCP server's `visualize` tool reads CSV and Arrow files from hosts that reject Python's default user agent, like `data.dtour.dev`
- ci: publish the GitHub release with the version's CHANGELOG section as its notes and `dtour.mcpb` attached, instead of creating a draft

### webapp

- feat: add an "Install MCP" button next to the intro video that explains how to install the MCP server in Claude Desktop, Claude Code, and other MCP apps, with an example prompt to try

## v0.5.0

### BREAKING CHANGES

Names now use "keyframe" for a stop on the tour and "preview" for its thumbnail in the gallery.

- **DtourSpec**: `previewScale: 1 | 0.75 | 0.5` → `previewSize: 'auto' | 'small' | 'medium' | 'large'`, `showKeyframeNumbers: boolean` → `previewKeyframeNumbers: 'auto' | 'visible' | 'hidden'`, `showKeyframeLoadings: boolean` → `previewLabelContent: 'auto' | 'description' | 'loadings'`
- **Atoms**: `showKeyframeNumbersAtom` → `previewKeyframeNumbersAtom`, `showKeyframeLoadingsAtom` → `previewLabelContentAtom`; `previewSizeAtom` is now exported; `selectedKeyframeAtom` is removed because the active preview now always follows the slider (`currentKeyframeAtom`)
- **Atoms**: `predefinedTourAtom` and `tourRejectedAtom` are now derived from the supplied tour and the data, so they are read-only
- **Component props**: `Dtour` and `DtourViewer` `views` → `keyframes`
- **Viewer functions**: `createDefaultViews` → `createDefaultKeyframes`
- **Python `TourResult`**: `views` → `keyframes`, `n_views` → `n_keyframes` (now a property), `views_raw` → `keyframes_raw`. The constructor takes `keyframes` as its only positional argument and no longer accepts `views` or `n_views`, e.g. `TourResult(keyframes, n_dims=5)`
- **Python widget**: `show_keyframe_loadings` → `preview_label_content`, `theme` → `theme_mode` (matching the spec's `themeMode`); `preview_size` now also accepts `"auto"`, which is the new default
- **Python `build_dtour_metadata` / `add_spec_to_parquet`**: `preview_scale` → `preview_size`, `show_keyframe_numbers` → `preview_keyframe_numbers`, `show_keyframe_loadings` → `preview_label_content`
- **Python `compute_metrics`**: `views` → `keyframes`
- **Python `build_dtour_metadata`**: tours with an `embedding` (all but `little_tour`) need `tour_dimensions`, the names of the embedding columns. It used to record the input features instead
- **DtourSpec**: `pointColorBy` can be an `[x, y]` column pair, so code reading it from `onSpecChange` must handle arrays
- **Scatter `Metadata`**: string columns of image URLs or data URIs are listed in the new `imageColumnNames` instead of `categoricalColumnNames`
- **Backward compatibility**: Parquet files with the old spec names still load. Old Python names still work but raise a `DeprecationWarning`, except in the `TourResult` constructor. Saved tours (`.npz` and Parquet) keep their format.

### python

- feat: `point_color_by` accepts an `[x, y]` pair of numeric columns for a 2D colormap, and the new `point_color_map_2d` traitlet and `build_dtour_metadata` argument pick the colormap
- feat: add a read-only `Widget.tour_family` property
- feat: add `preview_keyframe_numbers` and `preview_label_content` traitlets, so every preview setting is available from Python
- feat: add a `preview_label_visibility` traitlet and raise the `preview_count` limit from 16 to 32. `set_tour()` accepts tours of any length; longer tours preview a sample of their keyframes
- feat: add `tour_slider_spacing`, `tour_slider_visibility`, `min_point_size`, and `show_axes` traitlets, and the matching `build_dtour_metadata` arguments where missing
- feat: `Widget(data, tour)` takes the data the tour was computed from for every tour, and accepts both as positional arguments. For tours with an `embedding`, the widget adds the embedding columns itself, so `Widget(df, dtour.le_tour(df[features]))` just works; data that already starts with the embedding still works but warns. `Widget(tour=tour)` alone shows the embedding
- feat: tours find their columns by name, so the tour columns no longer need to come first. `little_tour` records the DataFrame's column names as `feature_names`, and tours with an embedding name its columns in the new `TourResult.embedding_names` (e.g., `LE1`, `UMAP1`, `frame1_x`; `embedding_0` for tours saved without names). The widget raises a `ValueError` when the data lacks the tour's columns or has a different number of rows, and keeps its previous data and tour
- feat: the `tour_dimensions` traitlet reaches the viewer. Without a tour, it sets the columns checked in the toolbar's column menu
- feat: `Widget.set_data(data, tour)` replaces the data and tour together, for when the rows or columns change
- feat: `Widget.save_spec_to_parquet()` saves the widget's data as shown, including the embedding columns, when called without a table. It raises a `ValueError` when a given table lacks the tour's columns
- feat: add `dtour-mcp`, an MCP server that shows tours inline in chat apps like Claude Desktop (`pip install "dtour[mcp]"`). Its `visualize` tool reads a CSV, Parquet, or Arrow file, computes a PCA, Laplacian Eigenmaps, or UMAP tour, and opens the viewer as an MCP App. Apps without MCP Apps support get a link to the viewer in the browser. The viewer tells the model what the user sees: the traversal mode and color column, the legend selection, and how selected points differ from the other rows
- feat: add a Claude Code plugin with the dtour skill and the MCP server (`/plugin install dtour --marketplace flekschas/dtour`)
- feat: add a Claude Desktop extension for the MCP server, attached to each GitHub release as `dtour.mcpb`. Opening it installs the server; Claude Desktop sets up Python and the dependencies itself. Build it with `pnpm build:mcpb`
- feat: add `dtour.link(*widgets)`, which keeps the lasso and legend selections of widgets showing the same points in sync and returns a function that unlinks them. It sets the new `link` traitlet, so the widgets link in the browser without a round trip through Python. With the static scatter (e.g., `Widget(df, tour_dimensions=["umap_x", "umap_y"])`), this compares a 2D embedding with a tour without another package
- feat: the MCP server's `visualize` tool takes `views`, up to 4 views of the same rows that the viewer shows side by side with linked selections, e.g., a PCA tour next to a 2D UMAP, or embeddings from two models. Each view can set its own `tour`, `columns`, `dimensions`, and `settings`. `dimensions` sets how many dimensions a tour moves through, and `2` shows a static 2D PCA or UMAP embedding. Two `columns` show as a static scatter. With several views, the legends start hidden. The tool's result lists one Parquet file per view, and `read_data` takes the view's index
- feat: add `tooltip_columns` and `tooltip_image_fit` traitlets and `build_dtour_metadata` arguments. `tooltip_columns` sets which columns the point tooltip lists and in what order, and `[]` hides the tooltip. String columns of image URLs or `data:image/...` URIs show as images, and `tooltip_image_fit` (`"contain"` or `"cover"`) sets how they fit their box
- feat: add a `legend_order` traitlet and `build_dtour_metadata` argument, which lists the given labels of the categorical color column first in the legend
- feat: the MCP server's `visualize` tool documents the `tooltip_columns` and `legend_order` settings
- fix: the widget keeps a snapshot of its data, so later changes to the source (e.g., a mutated numpy array or a consumed Arrow stream) don't change what it shows or saves, and raw Arrow IPC file bytes work like IPC stream bytes
- fix: keep label columns of pandas DataFrames — categorical, string, object, and boolean columns become Arrow string columns (with missing values as nulls), so `point_color_by` works with plain pandas input. Other types, like datetimes, are only included when listed in `from_pandas(columns=...)`. Column names that collide as strings (e.g., `1` and `"1"`) now raise a `ValueError`
- fix: preserve sequential interpolation (no "breathing") and show tour descriptions, keyframe labels, and loadings when a widget view opens, including in marimo. This also removes the tour-family console warning
- fix: `set_tour()` with a sequential tour now switches `tour_by` to `"parameter"` when the widget previously had a hyperdimensional tour
- fix: `preview_size` supports `"auto"` and uses it by default, so widgets pick the preview size from the available space like the web viewer
- fix: Parquet exports of embedding tours (`le_tour`, `umap_little_tour`, sequential tours) record the embedding columns as the tour dimensions instead of the input features, which broke files with extra numeric columns. `add_spec_to_parquet()` and `Widget.save_spec_to_parquet()` infer them from the table; `build_dtour_metadata()` requires `tour_dimensions` for these tours
- fix: `build_dtour_metadata()` and `add_spec_to_parquet()` record `tour_dimensions` without a tour as the spec's `tourDimensions`, so a Parquet file can name the columns of the viewer's own tour, or two columns for a static scatter. It used to be dropped
- fix: `selected_labels` and `selected_indices` replace each other also when set from Python, and emptying one only clears the viewer's selection when the other is empty too
- docs: document all tour generators in the README
- chore: explain how to build a missing widget bundle, and warn on import in a repo checkout when the bundle is older than its sources or build configuration
- chore: add `pnpm build:widget` to build the widget bundle together with the `@dtour/scatter` and `@dtour/viewer` packages it bundles
- chore: rename the private widget frontend package from `@dtour/python-build` to `@dtour/python-widget`
- chore: update `uv.lock` to match `pyproject.toml`

### scatter

- feat: selection requests (`setSelectionMask`, `lassoSelect`, `clearSelection`, `selectByColumn`) return an id that their result repeats, and `latestSelectionId()` tells whether a result belongs to a selection a newer request replaced. `selectByColumn` reports its rows, column, and labels in a new `columnSelectionResult` status, and repeating the latest column selection changes nothing
- feat: report a `lost` status when the WebGPU device or WebGL context is lost. Device loss used to be reported as an `error` status, and only when a frame failed
- feat: `setProjectionScale(scale)` scales the projected coordinates in the main view, the previews, and for selections, and `Metadata.sample` holds up to 1,024 evenly spaced rows, e.g., to estimate how far projections spread
- feat: string columns whose values are all image URLs (`http(s)` URLs ending in `.png`, `.jpg`, `.jpeg`, or `.webp`) or `data:image/png|jpeg|webp` URIs are image columns, listed in the new `Metadata.imageColumnNames`. They stay out of `categoricalColumnNames`, so they aren't offered for coloring, but `categoricalLabels` and `getPointData` still hold their values
- fix: treat string columns whose first value is null as categorical
- fix: category colors no longer shift when zooming in (e.g., orange turning yellow). Auto opacity still grows with zoom but now stops at 1

### viewer

- feat: `DtourSpec` covers 2D coloring and the tour columns: `pointColorBy` accepts an `[x, y]` column pair, `pointColorMap2d` picks the 2D colormap, and `tourDimensions` sets the columns of an auto-generated tour
- feat: add `tooltipColumns` to `DtourSpec`, the columns the point tooltip lists, in this order. `[]` hides the tooltip. By default, the tooltip lists image columns, the color column, the other categorical columns, then the tour's numeric columns, up to 10 text rows and a "+N more" row, instead of every column
- feat: the tooltip shows the values of image columns as images, at least 96px and at most 218px wide (their natural width in between), in a box with an aspect ratio between 1:1 and 2:1. Images at most 48px wide render pixelated. `tooltipImageFit: 'contain' | 'cover'` sets how they fit the box
- feat: add `legendOrder` to `DtourSpec`, labels the legend lists first, in this order. The other labels follow in their natural order. Colors and selections stay with their labels
- fix: `spec.pointColorMap` applies; it used to be ignored unless embedded in a Parquet file
- fix: tours over many columns fit the canvas and the previews. Their projections spread further than each column's range, e.g., up to 4 times as far for the 64 pixels of the handwritten digits, which put most points outside the view, emptied the previews, and made points faint after zooming out. Tours that spread wider than a typical tour of a few columns now scale their coordinates down, so the default zoom, the previews, and auto opacity work as for other tours
- fix: with `backend: 'auto'`, fall back to WebGL when WebGPU fails to start (e.g., Chrome's `Failed to create WebGPU Context Provider`), instead of showing a blank canvas. The viewer now sends data to the renderer only once it is ready, and `onScatterReady` is called at that point
- fix: when rendering fails anyway or the GPU is lost later, show a message over the canvas with a button that reloads the page
- fix: previews have a background in the viewer's color, so the slider's dashed line no longer shows through a blank preview
- fix: the viewer has a background in its color, so the page behind it no longer shows through as a 1px line between the canvas and a hidden legend
- fix: `onSelectionChange` reports an empty selection when the color column changes to one without a legend (none, numeric, or a 2D colormap), instead of leaving the last selection in place
- fix: a `null` spec field (e.g. `pointColorBy: null`) overrides the Parquet file's embedded setting instead of counting as unset
- feat: previews show keyframe numbers when some keyframes have no preview (`previewKeyframeNumbers: 'auto'`)
- feat: show up to 32 previews. Layouts for up to 16 previews are unchanged; larger counts use a wide perimeter grid with 4–6 rows
- feat: `CircularSlider` and `RadialChart` accept a `startAngle`, so both line up with the gallery that is actually shown
- feat: add `previewLabelVisibility: 'auto' | 'visible' | 'interactive' | 'hidden'` and a matching "Labels" toolbar control. `'interactive'` shows the label inside the preview on hover and for the current keyframe, so labels no longer take space from the previews. `'auto'` uses `'visible'` up to 16 previews and `'interactive'` above
- feat: add a `tourDimensions` prop to `Dtour` and `DtourViewer` naming the columns the `keyframes` project (default: the first p numeric columns). If they don't name one existing column per keyframe dimension, the viewer logs an error and shows an auto-generated tour instead, with its own keyframe count and without the rejected tour's labels. Without `keyframes`, `Dtour` uses the names as the columns checked in the toolbar's column menu
- feat: an auto-generated tour that projects two columns shows a static scatter of them: no gallery, slider, playback, axes, or traversal modes, and a "Tour: None" badge whose tooltip explains why. The order of `tourDimensions` decides which column is on the x-axis, both axes share one scale, so 2D embeddings keep their shape, and an untouched camera zooms to fit the points around the centering origin into the canvas, within the zoom limits. A PCA tour projects all numeric columns, so it stays a tour
- feat: add `link` to `DtourSpec`. Views in the same browser with the same id share their selections over a `BroadcastChannel`, also across tabs. Selections link by row: a legend selection shows in the legend of views colored by the same column, and as a point selection in the others. A view without a selection adopts the selection of the views it joins. Views must show the same rows in the same order; views with a different number of rows ignore each other
- feat: the legend sidebar fits its content, between 64px and 200px, until the user resizes it, so short labels like digits no longer leave empty space
- fix: the legend's resize handle reacts 2px to either side of its 1px line, so it's easier to grab
- fix: slow two-finger trackpad scrolls zoom smoothly. Zooming used the scroll's horizontal component whenever it wasn't zero, so the small sideways jitter of slow vertical scrolls made the view flicker between zooming in and out
- fix: tours with more keyframes than the gallery can show no longer stack all previews in the top-left corner. The gallery previews the 32 keyframes most evenly spaced along the tour (by normalized geodesic distance), always including the first and last, and the slider keeps a tick for every keyframe
- fix: align radial metric bars with the slider ticks for every preview count. Previously the bars were rotated away from the ticks for counts other than 4, 8, 12, and 16
- fix: show fewer previews instead of unusably small ones in narrow or short containers, such as phones. Each preview stays at least 24px, the shown keyframes are sampled like for long tours, and the gallery hides when not even two previews fit
- fix: the active preview always follows the slider. Clicking a preview moves the slider to it but no longer keeps it highlighted after scrubbing elsewhere
- fix: `DtourHandle.select()` and `clearSelection()` also clear the legend selection, so the legend no longer shows labels as selected after they were replaced or cleared
- fix: `onPointSelectionChange` no longer reports a selection that a newer one already replaced, e.g., a slow WebGPU lasso followed by a click
- fix: a legend selection that is cleared or replaced right away, e.g., from Python, no longer comes back after the clear, and `onSelectionChange` no longer briefly reports it again. Deselecting in the legend no longer erases a selection made right after it
- fix: gallery previews no longer show a blank, washed-out canvas in front of the real preview when the previews are rebuilt twice in quick succession
- chore: remove the dev-only warning about `views.length` differing from `previewCount`, which predefined tours no longer need
- chore: add a preview-fit regression check (`pnpm --filter @dtour/viewer check:preview-fit`) and run it in CI

### webapp

- feat: settings work as URL parameters named like the `DtourSpec` fields, e.g. `?url=…&pointColorBy=label&tourTraversal=manual`, and the URL follows settings changes, so the address bar always holds a link to the current settings (not manually dragged or grand tour projections). Picking an example sets `?dataset=`; loading a local file clears the link
- feat: example buttons show a preview video of their dataset that loops while the button is hovered or focused. In light mode the video is inverted with its hues kept
- feat: on screens from 1440px, 1600px, and 1920px wide, the example grid gets wider with larger gaps and taller buttons
- feat: `?link=<id>` links the selections of tabs that show the same rows. The link isn't saved with a file's other settings
- feat: `?views=[…]` shows several views side by side, e.g., a PCA tour next to a 2D UMAP. It's a JSON array with settings per view, where `data` names a view's own file; views without it show the `?url=` or `?dataset=` data, and settings outside `views` apply to all views. Views with the same `link` share their selections. `?layout=[[0,1],[2,3]]` arranges the views in rows by index, listing each view once (default: one row). The URL follows each view's settings, and a theme picked in one view applies to all
- feat: `?dataset=digits` opens the handwritten digits: a PCA tour of the 64 pixels next to a 2D UMAP, with linked selections and the digit's image on hover. It isn't listed on the homepage. `scripts/make_digits_example.py` builds its two files
- fix: a view's settings reach the URL and saved settings only once it shows its file. A view that hasn't loaded its file, e.g., one remounted by a dev hot reload, used to report default settings, which replaced the file's own, e.g., `pointColorBy: null` instead of the file's coloring
- fix: the webapp's responsive and hover styles (e.g., the example grid's `sm:` gap and the drop button's hover background) no longer lose to same-named classes from the viewer's stylesheet
- fix: `?url=` CSV files whose URL has a query string or fragment, e.g., a signed download link, are converted from CSV again
- fix: `?url=` and `?dataset=` links load their data without also needing `&benchmark`
- fix: `?dataset=` slugs load the example they name. Since the examples were reordered, they had loaded other examples (e.g., `lorenz` loaded Fashion MNIST), including in benchmark runs

### agents

- ai: add a dtour agent skill (`npx skills add flekschas/dtour`) with usage guidance, API references, and the paper
- ai: the skill explains how to build a dtour.dev link that opens data with given settings
- ai: the skill compares a UMAP with a PCA tour using two linked dtour widgets instead of jupyter-scatter
- ai: the skill covers the tooltip and legend order settings and dtour.dev links with several views

## v0.4.4

### python

- chore: lower the minimum Python to 3.10 (from 3.12) for broader availability — supports 3.10–3.13 (numpy/scikit-learn floors are set to the last series with 3.10 wheels)
- chore: slim the base dependencies to only what `dtour` imports at runtime (`anywidget`, `arro3-core`, `arro3-io`, `numpy`, `pyamg`, `scikit-learn`)
- chore: make `openTSNE` optional via `pip install 'dtour[tsne]'` — it's only used by the t-SNE tour engine (the default for `attraction_repulsion_tour`), like `umap`/`pymde`
- chore: drop `pyarrow` from the dependencies — all Arrow work (IPC, Parquet) goes through `arro3`; pyarrow is only consumed as an optional input format (duck-typed via `__arrow_c_stream__`), so it needs no declared dependency, same as pandas/polars
- chore: drop `jupyter-scatter`, `marimo`, and `matplotlib` from the package dependencies — none are used by `dtour` itself; they're only needed to run the demo notebooks (`pip install 'dtour[demo]'`). Jupyter/Marimo are host environments the consumer already provides. Dropping `jupyter-scatter` also unblocks Python 3.14, since it pulled in `geoindex-rs`, which has no 3.14 wheels
- chore: make `cev-metrics` optional via `pip install 'dtour[cev]'` — it's only needed for the `confusion` metric and ships wheels only for Python ≤3.12, so keeping it out of the base deps keeps the core install wheel-only on Python 3.13+
- ci: test the base install against Python 3.10, 3.11, 3.12, 3.13, and 3.14 (3.14 is allowed to fail until native deps like `pyamg` ship wheels for it)

## v0.4.3

### python

- chore: make `umap-learn` optional via `pip install 'dtour[umap]'`
- chore: set a minimum numba version for Python 3.12 support

### viewer

- feat: show a between-keyframe indicator for sequential tools to inform the user that between-keyframe projections should not be interpreted structurally for sequential tours

## v0.4.2

### viewer

- fix: set tour position on first load
- chore: add a visible button to exit grand mode
- chore: improve axis drag handle hover indication from panning
- chore: auto-fade out legend sidebar in grand tour mode
- chore: automatically color the generated "Gaussian blobs" and "Rings" examples
- chore: optimize landing page for portrait small screens (such that it displays nicely on a smartphone)

## v0.4.1

### scatter
- fix: detect WebGPU support (`detectBackend()`) and fall back to the WebGL2 backend when WebGPU or the `float32-blendable` feature is unavailable
- fix: explicitly enable the `EXT_float_blend` extension in the WebGL backend

### viewer
- fix: `backend` now defaults to `'auto'`, falling back to WebGL2 when WebGPU is unsupported (e.g. Firefox) instead of rendering nothing
- fix: logo in Safari which struggles hard with `stroke-dashoffset` and multi-path `<clipPath>`. Sad.

### webapp
- fix: default renderer to auto-detection (WebGPU with WebGL2 fallback)

## v0.4.0

### BREAKING CHANGES

- **Embedded config**: `EmbeddedConfig.tour` fields renamed — `views` → `keyframes`, `tourMode` → `family` (`'hyperdimensional' | 'sequential'`), `tourDescription` → `description`, `frameSummaries`/`tourFrameDescription` → `keyframeDescriptions`, `frameLoadings` → `keyframeLoadings` (now `KeyframeLoading[]` with `{primary, secondary}` shape instead of `[string, number][][]`)
- **Embedded config**: `nViews` and `nDims` removed from `EmbeddedConfig` type (only used internally during parsing)
- **Embedded config**: `tour.family` and `tour.dimensions` are now required — tours without valid values are rejected by the parser
- **DtourSpec**: `viewMode` → `tourTraversal`, `showFrameNumbers` → `showKeyframeNumbers`, `showFrameLoadings` → `showKeyframeLoadings`, `sliderSpacing` → `tourSliderSpacing`, `colorMap` → `pointColorMap`
- **Atoms**: `viewModeAtom` → `tourTraversalAtom`, `tourModeAtom` → `tourFamilyAtom`, `frameLoadingsAtom` → `keyframeLoadingsAtom`, `frameSummariesAtom`/`tourFrameDescriptionAtom` → `keyframeDescriptionsAtom`, `showFrameNumbersAtom` → `showKeyframeNumbersAtom`, `showFrameLoadingsAtom` → `showKeyframeLoadingsAtom`, `sliderSpacingAtom` → `tourSliderSpacingAtom`
- **Component props**: `tourMode` → `tourFamily`, `tourFrameDescription`/`frameSummaries` → `keyframeDescriptions`, `frameLoadings` → `keyframeLoadings`
- **Scatter API**: `setBases(bases, tourMode)` → `setBases(bases, tourFamily)` where `'sequential'` skips orthonormalization
- **Python `TourResult`**: `tour_mode` → `tour_family`, `tour_description` → `description`, `tour_frame_description`/`frame_summaries` → `keyframe_descriptions`
- **Python widget**: `show_frame_loadings` → `show_keyframe_loadings`, `view_mode` → `tour_traversal`
- **Python `build_dtour_metadata`**: `view_mode` → `tour_traversal`, `slider_spacing` → `tour_slider_spacing`, `color_map` → `point_color_map`, `show_frame_numbers` → `show_keyframe_numbers`, `show_frame_loadings` → `show_keyframe_loadings`
- **Python functions**: `sequential_tour`, `aligned_umap_tour` parameters renamed (`frame_summaries`/`tour_description`/`tour_frame_description` → `keyframe_descriptions`/`description`)
- **No backward compatibility**: old Parquet files and `.npz` tours with legacy field names are no longer parsed. Re-export data with the new format.

### python
- feat: `TourResult.from_parquet()` classmethod to extract tours from Parquet metadata
- feat: `tour_dimensions` traitlet for explicit tour column-name support
- feat: `centering` traitlet and spec parameter (`'midrange'` / `'mean'`)
- refactor: rename `spectrum_tour` → `attraction_repulsion_tour`
- fix: auto-coerce `tour_by` mismatches instead of raising errors

### scatter
- feat: configurable projection centering (`setCentering('midrange' | 'mean')`) with consistent normalization across WebGPU, WebGL, PCA, and residual-PC shaders
- feat: `tourMode` parameter on `setBases()` to skip orthonormalization for parameter tours
- feat: configurable `minPointSize` and `fillTarget` for density-adaptive point sizing
- feat: conditional zoom-based opacity scaling via `scaleOpacityByZoom`
- feat: 2D colormap rendering in WebGL shaders (LUT and Oklab polar)
- perf: columnar parquet streaming via `onChunk` avoids per-row object allocation for large datasets

### viewer
- feat: predefined tour support — locks column toggles, preview count, and Dims/PCA toggle
- feat: `expandBases()` maps subset-dimension tours into full column space
- feat: `minPointSize` rendering control with spec sync
- feat: zoom control reworked to percentage-based steps (25%–400%)
- feat: smooth guided-mode resume with basis-blend projection transition
- feat: projection-anchored hover highlight with per-point color
- feat: hover tooltip anchored to projection space with directional arrow
- feat: show color in point tooltip
- feat: add tour slider visibility settings
- feat: add ability to reset spec to default settings
- feat: configurable projection centering (midrange / mean)
- feat: drag-to-pan and zoom-about-cursor with toolbar toggle for scroll semantics
- fix: clear hover highlight and tooltip on projection change
- refactor: make toolbar design more responsive
- refactor: hide origin dot until axes are shown
- fix: apply resolved theme class to Radix portal container for light-mode support
- style: unify tooltip, popover, and dropdown backgrounds
- perf: spatial index rebuilds use imperative subscriptions to avoid 60fps re-renders in guided mode

### webapp
- feat: show parsing spinner until first render after data load
- feat: `serveDataDir` Vite plugin to serve monorepo `data/` directory in dev

## v0.3.0

### python
- feat: `sequential_tour` for warm-started DR sequences (UMAP, t-SNE, pymde, or custom callables)
- feat: `aligned_umap_tour` using UMAP's joint AlignedUMAP optimisation
- feat: `EmbeddingStep` dataclass for per-frame method/kwarg overrides
- refactor: `spectrum_tour` now delegates to `sequential_tour`

### scatter
- feat: 2D colormap encoding (two numeric columns mapped to procedural 2D colormaps)

### viewer
- feat: 2D colormap mode with 1D/2D toggle and colormap picker
- feat: hover tooltip with lazy point data loading
- feat: kdbush spatial index for sub-millisecond point picking (replaces O(n) GPU scan)
- perf: click-to-select is now synchronous on main thread (no worker round-trip)

### scatter
- feat: `getProjectedPositions()` API for client-side spatial indexing
- feat: `getPointData(index)` API for lazy column value readback
- refactor: remove `pickPoint` in favor of client-side kdbush spatial index
- fix: add `COPY_SRC` to data and categorical GPU buffers for readback

### python
- feat: spectrum tour with configurable parameters
- feat: bidirectional point selection sync via `selected_indices` traitlet
- feat: fine-grained point selections
- refactor: switch PyMDE regularization to concave log penalty
- chore: enforce synced `tourMode` and `tourBy` for parameter tours

### viewer
- feat: support preview counts 2-16 with U-shape and perimeter layouts
- feat: spectrum tour support and updated toolbar/gallery
- feat: bidirectional point selection sync
- fix: align circular slider ticks with gallery layout positions
- fix: account for frame summaries in selector size computation
- fix: suppress spurious `tourBy` coercion warnings
- fix: guard `parseEmbeddedConfig` log behind dev mode
- fix: lasso selection and vertical toolbar offset
- fix: point selection propagation

### scatter
- feat: bidirectional point selection sync
- fix: hardcoded preview canvas resolution -> now track layout size × DPR

### webapp
- feat: add CSV support

## v0.2.0

### python
- feat: LE, signed LE, and spectral Fisher / LDA tours
- feat: embed spec in Parquet files
- feat: tour descriptions and per-frame feature correlations
- fix: signed and Fisher tour correctness

### viewer
- feat: 3D manual rotation around the residual PC
- feat: equal-spacing slider and axis overlay in guided mode
- feat: frame numbers and feature correlation display
- fix: avoid race condition in worker communication

### scatter
- feat: 3D manual rotation around the residual PC
- perf: rendering and color encoding performance
- perf: better memory usage (specifically for the WebGPU backend)

## v0.1.0

Initial release.
