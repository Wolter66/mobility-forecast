# Регистрирует ежедневный запуск пайплайна в 06:00 и снимок GBFS каждые 15 минут (Планировщик заданий Windows).
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$daily = New-ScheduledTaskAction -Execute (Join-Path $root "scripts\run_pipeline.bat")
Register-ScheduledTask -TaskName "mobility-forecast-pipeline" -Action $daily `
    -Trigger (New-ScheduledTaskTrigger -Daily -At 6am) -Force
$gbfs = New-ScheduledTaskAction -Execute $py -Argument "-m src.ingest gbfs" -WorkingDirectory $root
$every15 = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 15)
Register-ScheduledTask -TaskName "mobility-forecast-gbfs" -Action $gbfs -Trigger $every15 -Force
Write-Host "Задачи зарегистрированы: mobility-forecast-pipeline (ежедневно 06:00), mobility-forecast-gbfs (каждые 15 мин)"
