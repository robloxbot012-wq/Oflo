# Generates a crisp multi-resolution monochrome pixel-art Windows .ico (16, 32, 48, 64, 128, 256)
# Brand emblem: Cloud-to-GPU Offload Conduit (zero letters, pure geometric pixel art).
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$outIco = Join-Path $PSScriptRoot 'app.ico'

# Exact 16x16 pixel-art grid:
#   . = #080809 (deep monochrome tile background)
#   W = #F4F4F2 (crisp monochrome foreground & 1-unit border)
#   D = #8A8A94 (pixel GPU pins & silicon die detail)
#   G = #3FE070 (glowing emerald live offload transfer core)
$sprite = @(
    'WWWWWWWWWWWWWWWW', # Row  0: crisp 1-unit pixel border
    'W..............W', # Row  1
    'W..............W', # Row  2
    'W.....WWWW.....W', # Row  3: stepped pixel cloud (top hump)
    'W...WWWWWWWW...W', # Row  4: stepped pixel cloud (mid)
    'W..WWWWWWWWWW..W', # Row  5: stepped pixel cloud (base)
    'W......WW......W', # Row  6: offload conduit shaft
    'W....WWGGWW....W', # Row  7: downward arrow shoulders + live emerald transfer core
    'W.....WGGW.....W', # Row  8: downward arrow taper + emerald flow
    'W......WW......W', # Row  9: arrow tip feeding GPU silicon die
    'W..DWWWWWWWWD..W', # Row 10: GPU silicon die top + side pins
    'W...W.WWWW.W...W', # Row 11: GPU die walls + inner silicon chip
    'W..DWWWWWWWWD..W', # Row 12: GPU silicon die bottom + side pins
    'W...D..DD..D...W', # Row 13: 3 pixel pins along bottom edge
    'W..............W', # Row 14
    'WWWWWWWWWWWWWWWW'  # Row 15: crisp 1-unit pixel border
)

if ($sprite.Count -ne 16) {
    throw "Expected 16 sprite rows, got $($sprite.Count)."
}
for ($ry = 0; $ry -lt 16; $ry++) {
    if ($sprite[$ry].Length -ne 16) {
        throw "Sprite row $ry has length $($sprite[$ry].Length), expected 16."
    }
}

function Render-IconPng([int]$size) {
    $bmp = New-Object System.Drawing.Bitmap($size, $size, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::None
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::NearestNeighbor
    $g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::Half
    $g.Clear([System.Drawing.Color]::Transparent)

    $brushes = @{
        '.' = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 8, 8, 9))
        'W' = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 244, 244, 242))
        'D' = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 138, 138, 148))
        'G' = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 63, 224, 112))
    }

    try {
        for ($y = 0; $y -lt 16; $y++) {
            $row = $sprite[$y]
            $y0 = [int][Math]::Floor($y * $size / 16.0)
            $y1 = [int][Math]::Floor(($y + 1) * $size / 16.0)
            $h = [Math]::Max(1, $y1 - $y0)
            for ($x = 0; $x -lt 16; $x++) {
                $ch = [string]$row[$x]
                if (-not $brushes.ContainsKey($ch)) {
                    throw "Unknown pixel token '$ch' at ($x, $y)."
                }
                $x0 = [int][Math]::Floor($x * $size / 16.0)
                $x1 = [int][Math]::Floor(($x + 1) * $size / 16.0)
                $w = [Math]::Max(1, $x1 - $x0)
                $g.FillRectangle($brushes[$ch], $x0, $y0, $w, $h)
            }
        }

        $ms = New-Object System.IO.MemoryStream
        try {
            $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
            return ,$ms.ToArray()
        } finally {
            $ms.Dispose()
        }
    } finally {
        foreach ($b in $brushes.Values) { $b.Dispose() }
        $g.Dispose()
        $bmp.Dispose()
    }
}

$sizes = @(16, 32, 48, 64, 128, 256)
$pngs = New-Object System.Collections.ArrayList
foreach ($s in $sizes) { [void]$pngs.Add((Render-IconPng $s)) }

$fs = [System.IO.File]::Open($outIco, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write)
$bw = New-Object System.IO.BinaryWriter($fs)
try {
    $bw.Write([uint16]0)
    $bw.Write([uint16]1)
    $bw.Write([uint16]$sizes.Count)

    $offset = 6 + (16 * $sizes.Count)
    for ($i = 0; $i -lt $sizes.Count; $i++) {
        $sz = $sizes[$i]
        $dim = if ($sz -ge 256) { [byte]0 } else { [byte]$sz }
        $data = $pngs[$i]
        $bw.Write($dim)
        $bw.Write($dim)
        $bw.Write([byte]0)
        $bw.Write([byte]0)
        $bw.Write([uint16]1)
        $bw.Write([uint16]32)
        $bw.Write([uint32]$data.Length)
        $bw.Write([uint32]$offset)
        $offset += $data.Length
    }
    for ($i = 0; $i -lt $sizes.Count; $i++) {
        $bw.Write([byte[]]$pngs[$i])
    }
} finally {
    $bw.Close()
    $fs.Close()
}
Write-Host "Generated $outIco ($((Get-Item -LiteralPath $outIco).Length) bytes, sizes: $($sizes -join ', '))"
