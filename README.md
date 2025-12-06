# LIF to TIFF Converter

A PySide6-based GUI application for converting Leica LIF microscopy files to TIFF format with advanced processing options.

## Screenshot

<img src="screenshot/lif_to_tiff.png" width="800">

## Features

- **Dual Backend Support**: Uses readlif or aicsimageio for maximum compatibility
- **Multiple Export Modes**:
  - Slices: Export each Z-plane as separate files
  - Stacks: Export Z-stacks as multi-page TIFF
  - MIP: Maximum Intensity Projection
- **Auto-brightness Adjustment**: Percentile-based normalization with gamma correction
- **Live Preview**: Real-time preview of selected scenes with adjustable brightness
- **Channel Filtering**: Select specific channels by index or name
- **Batch Processing**: Process multiple scenes from a single LIF file
- **Folder Structure Preservation**: Maintains organized output with scene mapping

## Requirements

```bash
pip install PySide6 numpy tifffile aicsimageio readlif
```

## Usage

### GUI Mode

```bash
python lif_to_tiff_gui.py
```

### Quick Start

1. **Select LIF File**: Click "LIF Seç..." to open your Leica LIF file
2. **Review Scenes**: The table shows all available scenes with dimensions (T, C, Z, Y×X)
3. **Select Scenes**: Check the scenes you want to export
4. **Configure Settings**:
   - **Export Mode**: Choose between slices, stacks, or MIP
   - **Bit Depth**: uint16 (recommended), uint8, or original
   - **Auto-brightness**: Enable percentile normalization
   - **Channel Filter**: Specify channels (e.g., "0,2" or "DAPI,GFP")
5. **Click Start**: Export begins with real-time progress updates

### Export Modes

#### Slices Mode
Exports each Z-plane as a separate TIFF file:
```
output/
  Scene_01/
    T000_C00-DAPI_Z000.tif
    T000_C00-DAPI_Z001.tif
    ...
```

#### Stacks Mode
Exports complete Z-stacks as multi-page TIFF:
```
output/
  Scene_01/
    T000_C00-DAPI_STACK.tif
    T000_C01-GFP_STACK.tif
```

#### MIP Mode
Exports maximum intensity projection:
```
output/
  Scene_01/
    T000_C00-DAPI_MIP.tif
    T000_C01-GFP_MIP.tif
```

## Auto-brightness Settings

- **Percentile Normalization**: Clips pixel values at specified percentiles (default: 1% - 99.8%)
- **Gamma Correction**: Adjust image brightness curve (default: 1.0)
- **Keyboard Shortcuts**:
  - `A`: Step through auto-brightness presets
  - `R`: Reset to default settings

## Live Preview

- Select a scene from the table to preview
- Preview shows T=0, first channel, MIP of Z-stack
- Adjust auto-brightness settings to see real-time changes
- Preview settings do NOT affect export (export uses configured settings)

## Output Structure

The converter creates organized folders with scene mapping:

```
output/
  LIF_filename/
    001__Scene_Name/
      T000_C00-ChannelName_*.tif
    002__Another_Scene/
      T000_C00-ChannelName_*.tif
    _index_map.csv
    _index_map.json
```

**Index mapping files** provide:
- Sequential numbering for scenes
- Original scene names and indices
- Dimensions (T, C, Z, Y, X)
- Channel names

## Channel Filtering

Filter channels by index or name:
- **By index**: `0,2` (exports channels 0 and 2)
- **By name**: `DAPI,GFP` (exports channels containing these names)
- **Leave blank**: Exports all channels

## Backend Selection

The application automatically tries:
1. **readlif** (faster, recommended)
2. **aicsimageio** (fallback, handles more formats)

If both fail, you'll see specific error messages for troubleshooting.

## Troubleshooting

### "LIF dosyası okunamadı"
- Install required packages: `pip install readlif aicsimageio`
- Check LIF file is not corrupted
- Try updating packages: `pip install --upgrade readlif aicsimageio`

### Memory Issues with Large Files
- Use "slices" mode instead of "stacks"
- Process scenes individually
- Reduce output bit depth to uint8

## License

MIT

## Dependencies

- **readlif**: Primary LIF reader (fast, lightweight)
- **aicsimageio**: Alternative reader with broader format support
- **tifffile**: TIFF file writing
- **PySide6**: GUI framework
- **numpy**: Array processing
