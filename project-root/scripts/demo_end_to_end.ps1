<#
.SYNOPSIS
  demo_end_to_end.ps1 - Simple E2E demo for API Tester (Generate -> Run -> Heal)

.DESCRIPTION
  Calls backend endpoints:
    POST /v1/generate_test    -> creates and persists a test
    POST /v1/run_test         -> executes the saved test
    POST /v1/heal             -> attempts self-heal if the test failed

  Usage:
    # from project-root
    pwsh .\scripts\demo_end_to_end.ps1

  Optional parameters:
    -ApiBase    (default http://localhost:8000)
    -Endpoint   (default /users)
    -Verbose

.NOTES
  - Make sure backend (uvicorn) and mock server are running:
      backend: http://localhost:8000
      mock server: http://localhost:9000
#>

param(
  [string]$ApiBase = "http://localhost:8000",
  [string]$Endpoint = "/users",
  [switch]$Verbose
)

function PrettyPrintJson($obj) {
  if ($null -eq $obj) { return }
  $obj | ConvertTo-Json -Depth 20
}

function PostJson($url, $body) {
  try {
    $json = $body | ConvertTo-Json -Depth 20
    if ($Verbose) { Write-Host "POST $url`n$json`n" -ForegroundColor DarkGray }
    return Invoke-RestMethod -Method Post -Uri $url -Body $json -ContentType "application/json"
  } catch {
    Write-Host "HTTP POST failed: $($_.Exception.Message)" -ForegroundColor Red
    return $null
  }
}

Write-Host "=== Demo: Generate -> Run -> Heal ==="
Write-Host "Backend base: $ApiBase"
Write-Host "Target endpoint (context): $Endpoint"
Write-Host ""

# 1) Generate a test
Write-Host "[1/4] Generating test from backend..." -ForegroundColor Cyan
$genBody = @{ endpoint = $Endpoint }
$genResp = PostJson "$ApiBase/v1/generate_test" $genBody

if ($null -eq $genResp) {
  Write-Host "Failed to call generate_test. Ensure backend is running." -ForegroundColor Red
  exit 1
}

$testId = $genResp.test_id
$testObj = $genResp.test

Write-Host "Generated test id: $testId" -ForegroundColor Green
Write-Host "Generated test JSON:"
PrettyPrintJson $testObj
Write-Host ""

# 2) Run the saved test
Write-Host "[2/4] Running saved test (test_id = $testId)..." -ForegroundColor Cyan
$runBody = @{ test_id = $testId }
$runResp = PostJson "$ApiBase/v1/run_test" $runBody

if ($null -eq $runResp) {
  Write-Host "Failed to call run_test." -ForegroundColor Red
  exit 1
}

$runId = $runResp.run_id
$result = $runResp.result

Write-Host "Run id: $runId" -ForegroundColor Green
Write-Host "Run result:"
PrettyPrintJson $result
Write-Host ""

$passed = $false
if ($result -and $result.passed) { $passed = $true }

if ($passed) {
  Write-Host "Result PASSED. ✅ No heal required." -ForegroundColor Green
  exit 0
}

Write-Host "Result did NOT pass. Will attempt self-heal." -ForegroundColor Yellow

# 3) Attempt self-heal
Write-Host "[3/4] Requesting self-heal..." -ForegroundColor Cyan
$healBody = @{
  test_id = $testId
  result  = $result
  context = "Demo run: automatic repair attempt. Provide minimal fixes."
}
$healResp = PostJson "$ApiBase/v1/heal" $healBody

if ($null -eq $healResp) {
  Write-Host "Failed to call heal endpoint." -ForegroundColor Red
  exit 1
}

Write-Host "Heal report:"
PrettyPrintJson $healResp
Write-Host ""

$healStatus = $healResp.status
if ($healStatus -eq "repaired" -or $healResp.report_saved -eq $true) {
  Write-Host "Self-heal reported SUCCESS (status: $healStatus)." -ForegroundColor Green
  if ($healResp.accepted_candidate) {
    Write-Host "Accepted candidate test (from heal):"
    PrettyPrintJson $healResp.accepted_candidate

    # Optionally run accepted candidate explicitly (backend usually runs it during heal)
    Write-Host ""
    Write-Host "[4/4] (Optional) Running accepted candidate to confirm..." -ForegroundColor Cyan
    $candidate = $healResp.accepted_candidate
    $runInlineBody = @{ test = $candidate }
    $runAccepted = PostJson "$ApiBase/v1/run_test" $runInlineBody
    Write-Host "Accepted candidate run result:"
    PrettyPrintJson $runAccepted
    Write-Host ""
  }
} else {
  Write-Host "Self-heal did not repair the test (status: $healStatus)." -ForegroundColor Yellow
  if ($healResp.candidates) {
    Write-Host "Candidates returned (validation / results):"
    PrettyPrintJson $healResp.candidates
  }
}

Write-Host "Demo complete." -ForegroundColor Cyan
