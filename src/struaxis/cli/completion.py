"""Static shell completion scripts for the struaxis CLI."""

from __future__ import annotations

COMMANDS: tuple[str, ...] = (
    "plan",
    "validate",
    "run",
    "resume",
    "status",
    "logs",
    "graph",
    "explain",
    "export",
    "gc",
    "costs",
    "clean",
    "doctor",
    "init",
    "plugins",
    "completion",
    "instances",
    "runpod",
)

GLOBAL_OPTIONS: tuple[str, ...] = (
    "--home",
    "--workspace",
    "--help",
    "--version",
)

COMMAND_OPTIONS: tuple[str, ...] = (
    "--config",
    "--pipeline",
    "--input",
    "--run-id",
    "--only",
    "--from",
    "--to",
    "--failed",
    "--retry-failed",
    "--force",
    "--force-node",
    "--no-cache",
    "--max-parallel",
    "--no-fail-fast",
    "--node",
    "--out",
    "--dry-run",
    "--json",
    "--format",
    "--yes",
    "--cas",
    "--shell",
    "--name",
)

SHELLS: tuple[str, ...] = ("bash", "zsh", "fish", "powershell")


def _bash_script() -> str:
    commands = " ".join(COMMANDS)
    global_options = " ".join(GLOBAL_OPTIONS)
    command_options = " ".join(COMMAND_OPTIONS)
    shells = " ".join(SHELLS)
    return f"""# bash completion for struaxis
_struaxis_completions() {{
    local cur prev commands global_options command_options
    COMPREPLY=()
    cur="${{COMP_WORDS[COMP_CWORD]}}"
    prev="${{COMP_WORDS[COMP_CWORD-1]}}"
    commands="{commands}"
    global_options="{global_options}"
    command_options="{command_options}"

    case "${{prev}}" in
        --home|--workspace|--config|--out)
            COMPREPLY=( $(compgen -f -- "${{cur}}") )
            return 0
            ;;
        --shell)
            COMPREPLY=( $(compgen -W "{shells}" -- "${{cur}}") )
            return 0
            ;;
        instances)
            COMPREPLY=( $(compgen -W "credit list start stop" -- "${{cur}}") )
            return 0
            ;;
        runpod)
            COMPREPLY=( $(compgen -W "balance list start stop terminate" -- "${{cur}}") )
            return 0
            ;;
    esac

    if [[ ${{COMP_CWORD}} -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "${{commands}} ${{global_options}}" -- "${{cur}}") )
    elif [[ "${{cur}}" == -* ]]; then
        COMPREPLY=( $(compgen -W "${{global_options}} ${{command_options}}" -- "${{cur}}") )
    else
        COMPREPLY=( $(compgen -f -- "${{cur}}") )
    fi
    return 0
}}
complete -F _struaxis_completions struaxis
"""


def _zsh_script() -> str:
    command_lines = "\n".join(
        f"        '{command}:struaxis {command} command'" for command in COMMANDS
    )
    return f"""#compdef struaxis
# zsh completion for struaxis
_struaxis() {{
    local -a commands
    commands=(
{command_lines}
    )
    _arguments -C \\
        '--home[Struaxis home directory]:directory:_files -/' \\
        '--workspace[Workspace root for relative paths]:directory:_files -/' \\
        '--config[TOML/JSON pipeline config file]:file:_files' \\
        '--pipeline[Pipeline factory module:callable or plugin name]:factory:' \\
        '--input[Pipeline input override NAME=VALUE]:override:' \\
        '--help[Show help]' \\
        '--version[Show struaxis version]' \\
        '1:command:->command' \\
        '*::arg:->args'
    case "$state" in
        command)
            _describe 'struaxis command' commands
            ;;
    esac
}}
compdef _struaxis struaxis
"""


def _fish_script() -> str:
    lines = [
        "# fish completion for struaxis",
        "# global options: " + " ".join(GLOBAL_OPTIONS),
        "# command options: " + " ".join(COMMAND_OPTIONS),
    ]
    for command in COMMANDS:
        lines.append(
            f'complete -c struaxis -n "__fish_use_subcommand" -a "{command}" '
            f'-d "struaxis {command} command"'
        )
    for option in GLOBAL_OPTIONS:
        flag = option.lstrip("-")
        if option in ("--home", "--workspace"):
            lines.append(f'complete -c struaxis -l {flag} -r -d "struaxis {flag} option"')
        else:
            lines.append(f'complete -c struaxis -l {flag} -d "struaxis {flag} option"')
    for option in COMMAND_OPTIONS:
        if option in GLOBAL_OPTIONS:
            continue
        flag = option.lstrip("-")
        takes_arg = option in (
            "--config",
            "--pipeline",
            "--input",
            "--run-id",
            "--only",
            "--from",
            "--to",
            "--force-node",
            "--max-parallel",
            "--node",
            "--out",
            "--format",
            "--shell",
            "--name",
        )
        suffix = " -r" if takes_arg else ""
        lines.append(f'complete -c struaxis -l {flag}{suffix} -d "struaxis {flag} option"')
    lines.append(
        'complete -c struaxis -n "__fish_seen_subcommand_from completion" '
        '-l shell -r -a "bash zsh fish powershell"'
    )
    lines.append(
        'complete -c struaxis -n "__fish_seen_subcommand_from init" -l name -r'
    )
    return "\n".join(lines) + "\n"


def _powershell_script() -> str:
    commands = ", ".join(f"'{command}'" for command in COMMANDS)
    global_options = ", ".join(f"'{option}'" for option in GLOBAL_OPTIONS)
    command_options = ", ".join(f"'{option}'" for option in COMMAND_OPTIONS)
    return f"""# PowerShell completion for struaxis
Register-ArgumentCompleter -Native -CommandName struaxis -ScriptBlock {{
    param($wordToComplete, $commandAst, $cursorPosition)
    $commands = @({commands})
    $globalOptions = @({global_options})
    $commandOptions = @({command_options})
    $tokens = @($commandAst.CommandElements | ForEach-Object {{ $_.Extent.Text }})
    $candidates = if ($tokens.Count -le 2) {{
        $commands + $globalOptions
    }} elseif ($wordToComplete.StartsWith('-')) {{
        $globalOptions + $commandOptions
    }} else {{
        $commands + $globalOptions + $commandOptions
    }}
    $candidates |
        Where-Object {{ $_ -like "$wordToComplete*" }} |
        Sort-Object -Unique |
        ForEach-Object {{
            [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)
        }}
}}
"""


def completion_script(shell: str) -> str:
    """Return a deterministic completion script for ``shell``."""

    normalized = str(shell).strip().lower()
    if normalized == "bash":
        return _bash_script()
    if normalized == "zsh":
        return _zsh_script()
    if normalized == "fish":
        return _fish_script()
    if normalized == "powershell":
        return _powershell_script()
    raise ValueError(f"unsupported shell: {shell!r}")


__all__ = ["COMMANDS", "GLOBAL_OPTIONS", "SHELLS", "completion_script"]
