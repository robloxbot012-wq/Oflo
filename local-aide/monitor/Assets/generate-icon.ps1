# Generates a crisp multi-resolution monochrome pixel-terminal Windows .ico (16, 32, 48, 64, 128, 256) for JStack Monitor
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$outIco = Join-Path $PSScriptRoot 'app.ico'

function Render-IconPng([int]$size) {
    $bmp = New-Object System.Drawing.Bitmap($size, $size, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::None
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::NearestNeighbor
    $g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::Half
    $g.Clear([System.Drawing.Color]::Transparent)

    # 16x16 pixel-grid unit scaled crisply to $size
    $u = [float]($size / 16.0)
    $bgBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 8, 8, 9))
    $fgBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 244, 244, 242))
    $dimBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 74, 74, 80))
    $liveBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 63, 224, 112))

    # 1. Sharp monochrome terminal tile fill
    $g.FillRectangle($bgBrush, 0, 0, $size, $size)

    # 2. Outer crisp pixel frame (1 grid unit thick)
    $b = [int][Math]::Max(1, [Math]::Round($u))
    $g.FillRectangle($fgBrush, 0, 0, $size, $b)
    $g.FillRectangle($fgBrush, 0, $size - $b, $size, $b)
    $g.FillRectangle($fgBrush, 0, 0, $b, $size)
    $g.FillRectangle($fgBrush, $size - $b, 0, $b, $size)

    # 3. Inner terminal header bar separator at row 4
    $g.FillRectangle($dimBrush, $b, [int][Math]::Round(3.5 * $u), $size - 2 * $b, $b)

    # 4. Top-right live pixel indicator (emerald square)
    $dotSize = [int][Math]::Max(2, [Math]::Round(1.6 * $u))
    $g.FillRectangle($liveBrush, [int][Math]::Round(12.2 * $u), [int][Math]::Round(1.3 * $u), $dotSize, $dotSize)

    # 5. Pixelated 3-tier JStack tree glyph inside terminal body (rows 5..14)
    # Cloud lead node (top-center)
    $g.FillRectangle($fgBrush, [int][Math]::Round(6.0 * $u), [int][Math]::Round(5.5 * $u), [int][Math]::Round(4.0 * $u), [int][Math]::Round(2.0 * $u))
    # Trunk stem down to translation bar
    $g.FillRectangle($fgBrush, [int][Math]::Round(7.5 * $u), [int][Math]::Round(7.5 * $u), [int][Math]::Max(1, [Math]::Round(1.0 * $u)), [int][Math]::Round(2.0 * $u))
    # Horizontal bus bar across 3 sub-agent columns
    $g.FillRectangle($fgBrush, [int][Math]::Round(3.0 * $u), [int][Math]::Round(9.5 * $u), [int][Math]::Round(10.0 * $u), [int][Math]::Max(1, [Math]::Round(1.0 * $u)))
    # 3 local-aide sub-agent pixel nodes
    $g.FillRectangle($fgBrush, [int][Math]::Round(2.5 * $u), [int][Math]::Round(11.0 * $u), [int][Math]::Round(2.5 * $u), [int][Math]::Round(2.5 * $u))
    $g.FillRectangle($liveBrush, [int][Math]::Round(6.75 * $u), [int][Math]::Round(11.0 * $u), [int][Math]::Round(2.5 * $u), [int][Math]::Round(2.5 * $u))
    $g.FillRectangle($fgBrush, [int][Math]::Round(11.0 * $u), [int][Math]::Round(11.0 * $u), [int][Math]::Round(2.5 * $u), [int][Math]::Round(2.5 * $u))

    $ms = New-Object System.IO.MemoryStream
    $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
    $bytes = $ms.ToArray()
    $ms.Dispose(); $bgBrush.Dispose(); $fgBrush.Dispose(); $dimBrush.Dispose(); $liveBrush.Dispose()
    $g.Dispose(); $bmp.Dispose()
    return ,$bytes
}

$sizes = @(16, 32, 48, 64, 128, 256)
$pngs = New-Object System.Collections.ArrayList
foreach ($s in $sizes) { [void]$pngs.Add((Render-IconPng $s)) }

$fs = [System.IO.File]::Open($outIco, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write)
$bw = New-Object System.IO.BinaryWriter($fs)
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
$bw.Close(); $fs.Close()
Write-Host "Generated $outIco ($((Get-Item $outIco).Length) bytes)"
