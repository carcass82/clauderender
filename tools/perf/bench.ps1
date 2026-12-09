# Performance and output regression bench for cr_viewer (Windows PowerShell 5.1 or later).
#
#   tools/perf/bench.ps1 -Label base                       run the matrix, store tools/perf/out/base/{results.csv,*.png,*.pfm}
#   tools/perf/bench.ps1 -Label new -Kernels swpt,gl       a subset
#   tools/perf/bench.ps1 -Compare base,new                 per row: speedup, memory change, whether the images are byte identical
#
# Each run is `cr_viewer --noui --novsync --frames N --stats`, N chosen per kernel (a path tracer frame is one sample per pixel).
# Frame time is the median over -Runs runs of the average of the frames after the first (the first is warm-up and reported on its own).
# A row that fails (crash, no STATS line) is recorded with empty numbers and shown as FAILED.
param(
    [string]$Label = '',
    [string[]]$Kernels = @('swpt', 'cudapt', 'vkpt', 'dx12pt', 'gl', 'vk', 'dx11', 'dx12', 'sw'),
    [string[]]$Scenes = @('cornell', 'spheres', 'helmet', 'glass'),
    [int]$Runs = 3,
    [int]$Width = 960,
    [int]$Height = 540,
    [string]$Viewer = '',
    [string[]]$Compare = @()
)

$ErrorActionPreference = 'Stop'
$root = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$outRoot = Join-Path $PSScriptRoot 'out'

# Frames per kernel: enough to average, short enough to finish (the CPU kernels are slow).
$frames = @{ swpt = 40; cudapt = 300; vkpt = 300; dx12pt = 300; gl = 300; vk = 300; dx11 = 300; dx12 = 300; sw = 15 }
$pathTracers = @('swpt', 'cudapt', 'vkpt', 'dx12pt')
$sceneFiles = @{ glass = 'assets/scenes/reference/glass.json' }

function Get-Median([double[]]$Values)
{
    $sorted = $Values | Sort-Object
    $n = $sorted.Count
    if ($n -eq 0) { return [double]::NaN }
    if ($n % 2 -eq 1) { return $sorted[($n - 1) / 2] }
    return ($sorted[$n / 2 - 1] + $sorted[$n / 2]) / 2
}

function Read-Stats([string]$Text)
{
    $line = ($Text -split "`r?`n" | Where-Object { $_ -like 'STATS *' } | Select-Object -Last 1)
    if (-not $line) { return $null }
    $result = @{}
    foreach ($pair in ($line.Substring(6) -split ' '))
    {
        $kv = $pair -split '=', 2
        if ($kv.Count -eq 2) { $result[$kv[0]] = [double]::Parse($kv[1], [Globalization.CultureInfo]::InvariantCulture) }
    }
    return $result
}

function Invoke-Bench
{
    if (-not $Label) { throw 'pass -Label <name> (or -Compare a,b)' }
    if (-not $Viewer)
    {
        foreach ($candidate in 'build\bin\Development\cr_viewer.exe', 'build\bin\cr_viewer.exe', 'build\bin\Release\cr_viewer.exe')
        {
            if (Test-Path (Join-Path $root $candidate)) { $Viewer = Join-Path $root $candidate; break }
        }
    }
    if (-not (Test-Path $Viewer)) { throw "cr_viewer not found, pass -Viewer" }

    $dir = Join-Path $outRoot $Label
    New-Item -ItemType Directory -Force $dir | Out-Null
    $rows = @()
    foreach ($scene in $Scenes)
    {
        $sceneFile = if ($sceneFiles.ContainsKey($scene)) { $sceneFiles[$scene] } else { "assets/scenes/$scene.json" }
        foreach ($kernel in $Kernels)
        {
            $png = Join-Path $dir "$kernel-$scene.png"
            $pfm = Join-Path $dir "$kernel-$scene.pfm"
            Remove-Item $png, $pfm -ErrorAction SilentlyContinue
            $arguments = @('--scene', $sceneFile, '--render', $kernel, '--noui', '--novsync', '--width', $Width, '--height', $Height,
                           '--frames', $frames[$kernel], '--stats', '--screenshot', $png)
            if ($pathTracers -contains $kernel) { $arguments += @('--screenshot-hdr', $pfm) }

            $avg = @(); $p95 = @(); $render = @(); $gpu = @(); $first = @(); $load = @(); $startup = @(); $peak = @()
            $failed = $false
            for ($run = 0; $run -lt $Runs; ++$run)
            {
                $stdout = [IO.Path]::GetTempFileName(); $stderr = [IO.Path]::GetTempFileName()
                $process = Start-Process -FilePath $Viewer -ArgumentList $arguments -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
                    -RedirectStandardOutput $stdout -RedirectStandardError $stderr
                $text = (Get-Content $stdout -Raw) + (Get-Content $stderr -Raw)
                Remove-Item $stdout, $stderr
                $stats = Read-Stats $text
                if ($process.ExitCode -ne 0 -or -not $stats) { $failed = $true; break }
                $avg += $stats['avg_ms']; $p95 += $stats['p95_ms']; $render += $stats['render_ms']; $gpu += $stats['gpu_ms']
                $first += $stats['first_frame_ms']; $load += $stats['scene_load_ms']; $startup += $stats['startup_ms']; $peak += $stats['peak_mb']
            }
            $row = [ordered]@{ scene = $scene; kernel = $kernel; status = if ($failed) { 'FAILED' } else { 'ok' } }
            foreach ($column in @(@('avg_ms', $avg), @('p95_ms', $p95), @('render_ms', $render), @('gpu_ms', $gpu), @('first_frame_ms', $first),
                                  @('scene_load_ms', $load), @('startup_ms', $startup)))
            {
                $row[$column[0]] = if ($failed) { '' } else { '{0:F3}' -f (Get-Median $column[1]) }
            }
            $row['peak_mb'] = if ($failed) { '' } else { '{0:F1}' -f ($peak | Measure-Object -Maximum).Maximum }
            $rows += [pscustomobject]$row
            Write-Host ('{0,-8} {1,-8} {2,-6} avg {3,9} ms  first {4,9} ms  load {5,8} ms  peak {6,8} MB' -f `
                $scene, $kernel, $row.status, $row.avg_ms, $row.first_frame_ms, $row.scene_load_ms, $row.peak_mb)
        }
    }
    $rows | Export-Csv -NoTypeInformation -Path (Join-Path $dir 'results.csv')
    Write-Host "wrote $(Join-Path $dir 'results.csv')"
}

function Invoke-Compare([string]$Before, [string]$After)
{
    $a = Import-Csv (Join-Path $outRoot "$Before\results.csv")
    $b = Import-Csv (Join-Path $outRoot "$After\results.csv")
    $table = foreach ($rowB in $b)
    {
        $rowA = $a | Where-Object { $_.scene -eq $rowB.scene -and $_.kernel -eq $rowB.kernel }
        if (-not $rowA) { continue }
        $same = 'n/a'
        foreach ($extension in 'png', 'pfm')
        {
            $fa = Join-Path $outRoot "$Before\$($rowB.kernel)-$($rowB.scene).$extension"
            $fb = Join-Path $outRoot "$After\$($rowB.kernel)-$($rowB.scene).$extension"
            if ((Test-Path $fa) -and (Test-Path $fb))
            {
                $equal = (Get-FileHash $fa).Hash -eq (Get-FileHash $fb).Hash
                $same = if ($same -eq 'n/a') { if ($equal) { 'same' } else { 'DIFF' } } elseif (-not $equal) { 'DIFF' } else { $same }
            }
        }
        if ($rowA.status -ne 'ok' -or $rowB.status -ne 'ok')
        {
            [pscustomobject]@{ scene = $rowB.scene; kernel = $rowB.kernel; before_ms = ''; after_ms = ''; speedup = ''; first_ms = ''; load_ms = ''; peak_mb = ''
                               images = "FAILED ($Before $($rowA.status), $After $($rowB.status))" }
            continue
        }
        [pscustomobject]@{
            scene   = $rowB.scene
            kernel  = $rowB.kernel
            before_ms = '{0:F3}' -f [double]$rowA.avg_ms
            after_ms  = '{0:F3}' -f [double]$rowB.avg_ms
            speedup = '{0:F2}x' -f ([double]$rowA.avg_ms / [double]$rowB.avg_ms)
            first_ms = '{0:F0} -> {1:F0}' -f [double]$rowA.first_frame_ms, [double]$rowB.first_frame_ms
            load_ms = '{0:F0} -> {1:F0}' -f ([double]$rowA.scene_load_ms + [double]$rowA.startup_ms), ([double]$rowB.scene_load_ms + [double]$rowB.startup_ms)
            peak_mb = '{0:F0} -> {1:F0}' -f [double]$rowA.peak_mb, [double]$rowB.peak_mb
            images  = $same
        }
    }
    $table | Format-Table -AutoSize
}

if ($Compare.Count -eq 2) { Invoke-Compare $Compare[0] $Compare[1] } else { Invoke-Bench }
