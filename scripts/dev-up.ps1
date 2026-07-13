[CmdletBinding()]
param(
    [ValidateRange(10, 600)]
    [int]$TimeoutSeconds = 180
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repositoryRoot = Split-Path -Parent $PSScriptRoot
$deadline = [DateTimeOffset]::UtcNow.AddSeconds($TimeoutSeconds)

Push-Location $repositoryRoot
try {
    & docker compose config --quiet
    if ($LASTEXITCODE -ne 0) {
        throw "docker compose config falhou"
    }

    & docker compose up -d
    if ($LASTEXITCODE -ne 0) {
        throw "docker compose up falhou"
    }

    while ([DateTimeOffset]::UtcNow -lt $deadline) {
        $services = @(
            & docker compose ps -a --format json |
                ForEach-Object { $_ | ConvertFrom-Json }
        )
        if ($LASTEXITCODE -ne 0) {
            throw "docker compose ps falhou"
        }

        $byName = @{}
        foreach ($service in $services) {
            $byName[[string]$service.Service] = $service
        }

        $minio = $byName["minio"]
        $postgres = $byName["postgres"]
        $initializer = $byName["minio-init"]

        if (
            $null -ne $initializer -and
            $initializer.State -eq "exited" -and
            [int]$initializer.ExitCode -ne 0
        ) {
            & docker compose logs --no-color minio-init
            throw "minio-init terminou com código $($initializer.ExitCode)"
        }

        if (
            $null -ne $minio -and
            $minio.Health -eq "healthy" -and
            $null -ne $postgres -and
            $postgres.Health -eq "healthy" -and
            $null -ne $initializer -and
            $initializer.State -eq "exited" -and
            [int]$initializer.ExitCode -eq 0
        ) {
            Write-Host "Ambiente local pronto: MinIO e PostgreSQL saudáveis; bucket inicializado."
            & docker compose ps -a
            return
        }

        Start-Sleep -Seconds 1
    }

    & docker compose ps -a
    throw "timeout aguardando o ambiente local ficar pronto ($TimeoutSeconds s)"
}
finally {
    Pop-Location
}
