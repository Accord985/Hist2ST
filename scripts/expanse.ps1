# Run from PowerShell with an existing OpenSSH Host named expanse.
$ErrorActionPreference = 'Stop'
$remote = @'
echo Connected as $(whoami) on $(hostname)
module load sdsc || exit 1
echo CPU allocations
expanse-client user -r expanse || echo CPU allocation query failed
echo GPU allocations
expanse-client user -r expanse_gpu || echo GPU allocation query failed
command -v sbatch || echo Slurm unavailable
echo Existing personal project directories
for dir in /expanse/lustre/projects/*/$USER; do
    if [[ -d $dir && -w $dir ]]; then echo $dir; fi
done
echo Enter your assigned writable project directory to create hist2st inside it.
echo Press Enter to skip setup and open a login shell.
IFS= read -r parent || exit 1
if [[ -n $parent ]]; then
    if [[ $parent =~ ^/expanse/lustre/projects/[-a-zA-Z0-9_./]+$ ]] &&
       cd -P -- $parent && [[ $PWD == /expanse/lustre/projects/* && -w . ]]; then
        umask 077
        mkdir -p hist2st/{repo,data,runs,logs} || exit 1
        cd hist2st || exit 1
        export HIST2ST_DATA_DIR=$PWD/data
        echo Workspace ready at $PWD
    else
        echo Invalid or unwritable project directory. Setup skipped.
    fi
fi
exec bash -l
'@

# Keep stdin attached to the terminal for SSH authentication and the remote shell.
$remote = $remote.Replace("`r", "")
ssh.exe -t expanse "bash -lc '$remote'"
if ($LASTEXITCODE -ne 0) { throw "Expanse SSH exited with status $LASTEXITCODE" }
