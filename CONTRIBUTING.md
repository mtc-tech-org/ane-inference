# Contributing to ANE Inference

## Getting Started

1. Install [Mise](https://mise.jdx.dev/):
   ```bash
   curl https://mise.run | sh
   ```

2. Clone and trust the repo:
   ```bash
   git clone <repo>
   cd ane-inference
   mise trust
   ```

3. Build and test:
   ```bash
   mise run build
   ```

## Development Workflow

We use Mise for all development tasks. Common commands:

```bash
mise run dev        # Build with debug symbols
mise run test       # Run tests
mise run format     # Format code
mise run check      # Static analysis
```

## Code Style

- Follow existing code conventions
- Use `mise run format` before committing
- Run `mise run check` to catch potential issues

## Building

The project uses Objective-C and requires macOS 15+ on Apple Silicon.

### Debug Build
```bash
mise run dev
```

### Release Build
```bash
mise run release
```

## Adding New Tasks

Edit `.mise.toml` to add new tasks:

```toml
[tasks.your-task]
description = "Description of your task"
run = "commands to run"
```

## Testing Changes

Before submitting a PR:

1. Build successfully: `mise run build`
2. Format code: `mise run format`
3. Run checks: `mise run check`
4. Test with a model if possible

## Pull Request Guidelines

- Create a feature branch from `main`
- Use descriptive commit messages
- Reference issues in PR description
- Ensure all checks pass
- Keep changes focused and atomic

## Architecture

See [NOTES.md](NOTES.md) for detailed architecture notes.

Key components:
- `include/ane_runtime.h` - ANE API wrapper
- `include/stories_mil.h` - MIL program generation
- `src/main.m` - Entry point and generation loop

## Questions?

Open an issue for questions or discussions.
