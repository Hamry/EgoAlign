# Recompresses an MP4 with Windows' own transcoder (Windows PowerShell 5.1).
# powershell -File shrink.ps1 IN.mp4 OUT.mp4 [BITRATE]
param([string]$In, [string]$Out, [uint32]$Bitrate = 6000000)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
[void][Windows.Media.Transcoding.MediaTranscoder, Windows.Media, ContentType = WindowsRuntime]
[void][Windows.Media.MediaProperties.MediaEncodingProfile, Windows.Media, ContentType = WindowsRuntime]
$methods = [System.WindowsRuntimeSystemExtensions].GetMethods()
function Wait-Result($Operation, [type]$Type) {
    $asTask = $methods | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
    $asTask.MakeGenericMethod($Type).Invoke($null, @($Operation)).GetAwaiter().GetResult()
}
New-Item -ItemType File -Force $Out | Out-Null
$source = Wait-Result ([Windows.Storage.StorageFile]::GetFileFromPathAsync((Resolve-Path $In).Path)) ([Windows.Storage.StorageFile])
$target = Wait-Result ([Windows.Storage.StorageFile]::GetFileFromPathAsync((Resolve-Path $Out).Path)) ([Windows.Storage.StorageFile])
$mp4 = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality]::HD1080p)
$mp4.Audio = $null
$mp4.Video.Bitrate = $Bitrate
$mp4.Video.FrameRate.Numerator = 30; $mp4.Video.FrameRate.Denominator = 1
$job = Wait-Result ([Windows.Media.Transcoding.MediaTranscoder]::new().PrepareFileTranscodeAsync($source, $target, $mp4)) ([Windows.Media.Transcoding.PrepareTranscodeResult])
if (-not $job.CanTranscode) { throw "cannot transcode: $($job.FailureReason)" }
$asTask = $methods | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncActionWithProgress`1' } | Select-Object -First 1
[void]$asTask.MakeGenericMethod([double]).Invoke($null, @($job.TranscodeAsync())).GetAwaiter().GetResult()
