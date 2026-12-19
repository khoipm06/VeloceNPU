$ErrorActionPreference = 'Stop'

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$installation = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if ($LASTEXITCODE -ne 0 -or -not $installation) {
    throw 'Visual Studio with the x64 C++ toolset was not found.'
}

$devCmd = Join-Path $installation 'Common7\Tools\VsDevCmd.bat'
$start = [System.Diagnostics.ProcessStartInfo]::new()
$start.FileName = $env:ComSpec
$start.Arguments = '/d /s /u /c "call "{0}" -no_logo -arch=amd64 -host_arch=amd64 && set"' -f $devCmd
$start.UseShellExecute = $false
$start.RedirectStandardOutput = $true
$start.StandardOutputEncoding = [System.Text.Encoding]::Unicode
$process = [System.Diagnostics.Process]::Start($start)
try {
    $output = $process.StandardOutput.ReadToEnd()
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) {
        throw "VsDevCmd.bat failed with exit code $($process.ExitCode).`n$output"
    }
} finally {
    $process.Dispose()
}

$current = [System.Environment]::GetEnvironmentVariables()
$updates = foreach ($line in ($output -split '\r?\n')) {
    if ($line -match '^(\w[^=]*)=(.*)$') {
        $name, $value = $Matches[1], $Matches[2]
        if ($name -notmatch '^(GITHUB_|RUNNER_|NODE_OPTIONS$)' -and $current[$name] -cne $value) {
            $line
        }
    }
}
if ($updates) {
    $utf8 = [System.Text.UTF8Encoding]::new($false)
    [System.IO.File]::AppendAllLines($env:GITHUB_ENV, [string[]]$updates, $utf8)
}
