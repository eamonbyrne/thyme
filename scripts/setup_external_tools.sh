#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL_DIR="${ROOT_DIR}/external"
VENV_ROOT="${EXTERNAL_DIR}/.venvs"

PYTHON_BIN="${PYTHON_BIN:-python3}"
LIGANDMPNN_REPO_URL="${LIGANDMPNN_REPO_URL:-https://github.com/eamonbyrne/LigandMPNN.git}"
LIGANDMPNN_REF="${LIGANDMPNN_REF:-}"
LIGANDMPNN_DIR="${LIGANDMPNN_DIR:-${EXTERNAL_DIR}/LigandMPNN}"
LIGANDMPNN_PYTHON_MODE="${LIGANDMPNN_PYTHON_MODE:-venv}"
LIGANDMPNN_VENV_DIR="${LIGANDMPNN_VENV_DIR:-${VENV_ROOT}/ligandmpnn}"
DOWNLOAD_LIGANDMPNN_MODELS="${DOWNLOAD_LIGANDMPNN_MODELS:-0}"
INSTALL_TORCH="${INSTALL_TORCH:-1}"

MHCNUGGETS_REPO_URL="${MHCNUGGETS_REPO_URL:-https://github.com/eamonbyrne/mhcnuggets.git}"
MHCNUGGETS_REF="${MHCNUGGETS_REF:-}"
MHCNUGGETS_DIR="${MHCNUGGETS_DIR:-${EXTERNAL_DIR}/mhcnuggets}"
MHCNUGGETS_PYTHON_MODE="${MHCNUGGETS_PYTHON_MODE:-venv}"
MHCNUGGETS_VENV_DIR="${MHCNUGGETS_VENV_DIR:-${VENV_ROOT}/mhcnuggets}"

log() {
  printf '[setup_external_tools] %s\n' "$*"
}

ensure_virtualenv_tool() {
  if ! "${PYTHON_BIN}" -m virtualenv --version >/dev/null 2>&1; then
    log "Installing virtualenv helper into the main Python environment"
    "${PYTHON_BIN}" -m pip install virtualenv
  fi
}

create_isolated_python() {
  local env_dir="$1"
  mkdir -p "$(dirname "${env_dir}")"

  if [[ -x "${env_dir}/bin/python" ]]; then
    return 0
  fi

  log "Creating environment at ${env_dir}"
  if "${PYTHON_BIN}" -m venv "${env_dir}"; then
    return 0
  fi

  log "python -m venv failed; retrying with virtualenv"
  ensure_virtualenv_tool
  "${PYTHON_BIN}" -m virtualenv "${env_dir}"
}

clone_or_update_repo() {
  local repo_url="$1"
  local target_dir="$2"
  local ref="$3"

  mkdir -p "$(dirname "${target_dir}")"

  if [[ -d "${target_dir}/.git" ]]; then
    log "Updating $(basename "${target_dir}") in ${target_dir}"
    git -C "${target_dir}" fetch --tags --prune origin
  elif [[ -d "${target_dir}" ]]; then
    log "Directory ${target_dir} exists but is not a git checkout; leaving it unchanged"
  else
    log "Cloning ${repo_url} -> ${target_dir}"
    git clone "${repo_url}" "${target_dir}"
  fi

  if [[ -n "${ref}" && -d "${target_dir}/.git" ]]; then
    log "Checking out ${ref} in ${target_dir}"
    git -C "${target_dir}" checkout "${ref}"
  fi
}

install_repo_requirements() {
  log "Installing this repository in editable mode"
  "${PYTHON_BIN}" -m pip install -e "${ROOT_DIR}"
}

install_ligandmpnn() {
  if [[ ! -d "${LIGANDMPNN_DIR}" ]]; then
    log "Skipping LigandMPNN install; checkout not found"
    return
  fi

  local ligand_python="${PYTHON_BIN}"
  if [[ "${LIGANDMPNN_PYTHON_MODE}" == "venv" ]]; then
    create_isolated_python "${LIGANDMPNN_VENV_DIR}"
    ligand_python="${LIGANDMPNN_VENV_DIR}/bin/python"
    log "Installing LigandMPNN into isolated venv"
    "${ligand_python}" -m pip install --upgrade pip setuptools wheel
  else
    log "Installing LigandMPNN into the main Python environment"
  fi

  if [[ -f "${LIGANDMPNN_DIR}/requirements.txt" ]]; then
    log "Installing LigandMPNN requirements"
    "${ligand_python}" -m pip install -r "${LIGANDMPNN_DIR}/requirements.txt"
  fi

  if [[ "${INSTALL_TORCH}" == "1" ]]; then
    log "Installing torch packages for LigandMPNN"
    "${ligand_python}" -m pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
  fi

  log "Installing additional LigandMPNN support packages"
  "${ligand_python}" -m pip install prody ml-collections pyyaml

  if [[ "${DOWNLOAD_LIGANDMPNN_MODELS}" == "1" && -f "${LIGANDMPNN_DIR}/get_model_params.sh" ]]; then
    log "Downloading LigandMPNN model params"
    (
      cd "${LIGANDMPNN_DIR}"
      bash ./get_model_params.sh "./model_params"
    )
  elif [[ "${DOWNLOAD_LIGANDMPNN_MODELS}" == "1" ]]; then
    log "Skipping LigandMPNN model download; get_model_params.sh not found in ${LIGANDMPNN_DIR}"
  else
    log "Skipping LigandMPNN model download; set DOWNLOAD_LIGANDMPNN_MODELS=1 to enable it"
  fi
}

install_mhcnuggets() {
  if [[ ! -d "${MHCNUGGETS_DIR}" ]]; then
    log "Skipping MHCnuggets install; checkout not found"
    return
  fi

  if [[ "${MHCNUGGETS_PYTHON_MODE}" == "venv" ]]; then
    create_isolated_python "${MHCNUGGETS_VENV_DIR}"
    local mhc_python="${MHCNUGGETS_VENV_DIR}/bin/python"
    log "Installing MHCnuggets into isolated venv"
    "${mhc_python}" -m pip install --upgrade pip setuptools wheel
    "${mhc_python}" -m pip install -e "${MHCNUGGETS_DIR}"
    log "Set metrics.immunogenicity.mhcnuggets_python_binary to ${mhc_python}"
  else
    log "Installing MHCnuggets into the main Python environment"
    "${PYTHON_BIN}" -m pip install -e "${MHCNUGGETS_DIR}"
    log "Set metrics.immunogenicity.mhcnuggets_python_binary to ${PYTHON_BIN}"
  fi
}

main() {
  mkdir -p "${EXTERNAL_DIR}"

  if [[ -z "${LIGANDMPNN_REF}" ]]; then
    log "LIGANDMPNN_REF is empty; pinning to a commit or tag is strongly recommended"
  fi
  if [[ -z "${MHCNUGGETS_REF}" ]]; then
    log "MHCNUGGETS_REF is empty; pinning to a commit or tag is strongly recommended"
  fi

  clone_or_update_repo "${LIGANDMPNN_REPO_URL}" "${LIGANDMPNN_DIR}" "${LIGANDMPNN_REF}"
  install_repo_requirements
  install_ligandmpnn

  clone_or_update_repo "${MHCNUGGETS_REPO_URL}" "${MHCNUGGETS_DIR}" "${MHCNUGGETS_REF}"
  install_mhcnuggets

  log "External tool setup complete"
  if [[ "${LIGANDMPNN_PYTHON_MODE}" == "venv" ]]; then
    log "Use ${LIGANDMPNN_VENV_DIR}/bin/python for ligandmpnn.python_binary"
  fi
  if [[ "${MHCNUGGETS_PYTHON_MODE}" == "venv" ]]; then
    log "Use ${MHCNUGGETS_VENV_DIR}/bin/python for metrics.immunogenicity.mhcnuggets_python_binary"
  fi
}

main "$@"
