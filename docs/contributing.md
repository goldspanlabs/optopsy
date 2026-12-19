# Contributing to Optopsy

Thank you for your interest in contributing to Optopsy! This guide will help you get started.

## Development Setup

### 1. Clone the Repository

```bash
git clone https://github.com/kosurucs/OptionTrading.AmoSave.git
cd OptionTrading.AmoSave
```

### 2. Install Dependencies

```bash
uv sync --extra live
```

### 3. Install Pre-commit Hooks

```bash
uv run pre-commit install --hook-type pre-push
```

### 4. Verify Installation

```bash
uv run pytest tests/ -v
```

## Development Workflow

### Running Tests

```bash
# Run all tests
uv run pytest tests/ -v

# Run specific test file
uv run pytest tests/test_strategies.py -v

# Run tests matching a pattern
uv run pytest tests/ -k "butterfly" -v
```

### Code Formatting and Linting

Optopsy uses [Ruff](https://github.com/astral-sh/ruff) for formatting and linting:

```bash
# Check formatting
uv run ruff format --check optopsy/ tests/

# Auto-format code
uv run ruff format optopsy/ tests/

# Lint code
uv run ruff check optopsy/ tests/

# Lint and auto-fix
uv run ruff check --fix optopsy/ tests/

# Type check
uv run ty check optopsy/
```

**Important:** All code must pass `ruff format`, `ruff check`, and `ty check` before submitting a PR.

## Adding a New Strategy

Follow these steps to add a new options strategy:

### 1. Define Strategy in `strategies.py`

Add a public function and helper if needed:

```python
def new_strategy(data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """
    Generate new strategy statistics.

    A clear description of what this strategy does, including:
    - Leg composition
    - Market outlook
    - Profit/loss characteristics

    Args:
        data: DataFrame containing option chain data
        **kwargs: Optional strategy parameters

    Returns:
        DataFrame with strategy performance statistics
    """
    return _helper(data, leg_def=[...], **kwargs)
```

### 2. Add Validation Rules (if needed)

If your strategy has strike constraints, add them to `rules.py`:

```python
def _rule_new_strategy_strikes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate strike ordering for new strategy.

    Rule: [Describe your rule here]
    """
    # Implementation
    return df[mask]
```

### 3. Declare Output and Simulation Contracts

Strategy engines should use an immutable `OutputSpec` from
`optopsy.definitions` to declare required raw columns, optional raw columns,
and aggregation keys. Reuse the family specification when possible; use
`dataclasses.replace` for strategy-specific grouping keys. The historical
`*_internal_cols` and `*_external_cols` lists are compatibility copies and
should not be used to configure new engine code.

If the strategy supports `simulate()`, declare its `TradeLayout` (`SINGLE`,
`MULTI`, or `CALENDAR`) in a `StrategySpec`. Its `TradeSchema` validates the
raw price and date columns at the simulation boundary. Keep prices as
vectorized DataFrame columns; normalized trades use signed `entry_cost` and
`exit_proceeds` (negative `entry_cost` means a credit).

### 4. Export in `__init__.py`

Add your strategy to the exports:

```python
from .strategies import (
    # ... existing strategies
    new_strategy,
)

__all__ = [
    # ... existing strategies
    "new_strategy",
]
```

### 5. Add Tests

Create tests in `tests/test_strategies.py`:

```python
def test_new_strategy(sample_data):
    """Test new strategy returns expected output."""
    results = op.new_strategy(sample_data)

    assert isinstance(results, pd.DataFrame)
    assert len(results) > 0
    assert 'mean' in results.columns
    # Additional assertions
```

### 6. Update Documentation

Add documentation to the appropriate strategy category file in `docs/strategies/`.

## Pull Request Guidelines

### Before Submitting

- [ ] All tests pass (`uv run pytest tests/ -v`)
- [ ] Code is formatted with Ruff (`uv run ruff format optopsy/ tests/`)
- [ ] Linting passes (`uv run ruff check optopsy/ tests/`)
- [ ] Type checking passes (`uv run ty check optopsy/`)
- [ ] New features have tests
- [ ] New strategies have documentation
- [ ] Docstrings follow existing style (Google format)
- [ ] Type hints are included

### PR Description

Include in your PR description:
- What changes you made
- Why you made them
- How to test the changes
- Any breaking changes

### Example PR Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
How to test these changes

## Checklist
- [ ] Tests pass
- [ ] Code formatted with Ruff
- [ ] Documentation updated
- [ ] Type hints included
```

## Code Style Guidelines

### Docstrings

Use Google-style docstrings:

```python
def function_name(param1: str, param2: int) -> bool:
    """
    Brief description of function.

    Longer description if needed, explaining behavior,
    edge cases, or important details.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Description of return value

    Raises:
        ValueError: When param1 is invalid
    """
    pass
```

### Type Hints

Always include type hints:

```python
from typing import Any, Dict, List
import pandas as pd

def process_data(
    data: pd.DataFrame,
    params: Dict[str, Any]
) -> List[pd.DataFrame]:
    ...
```

### Function Naming

- Public functions: `snake_case` (e.g., `long_calls`)
- Private functions: `_snake_case` (e.g., `_process_strategy`)
- Constants: `UPPER_CASE` (rarely used)

## Testing Guidelines

### Test Structure

```python
def test_feature_name(sample_data):
    """Test that feature behaves correctly."""
    # Arrange
    expected_result = ...

    # Act
    actual_result = function_under_test(sample_data)

    # Assert
    assert actual_result == expected_result
```

### Fixtures

Use pytest fixtures for common test data:

```python
@pytest.fixture
def sample_data():
    """Generate sample options data for testing."""
    return pd.DataFrame({...})
```

### Coverage

Aim for high test coverage on public APIs. Not every internal function needs tests, but all public strategy functions should be tested.

## Documentation

### Building Docs Locally

```bash
# Install MkDocs and required plugins
pip install mkdocs mkdocs-material "mkdocstrings[python]"

# Serve docs locally
mkdocs serve

# Visit http://127.0.0.1:8000
```

### Documentation Structure

- `docs/index.md` - Home page
- `docs/getting-started.md` - Installation and quick start
- `docs/strategies/` - Strategy-specific documentation
- `docs/parameters.md` - Parameter reference
- `docs/examples.md` - Usage examples
- `docs/api-reference.md` - Auto-generated API docs

## Reporting Issues

### Bug Reports

Include:
- Python version
- Optopsy version
- Minimal reproducible example
- Expected vs actual behavior
- Error messages/tracebacks

### Feature Requests

Describe:
- The problem you're trying to solve
- How you envision the solution
- Any alternatives you've considered
- Whether you're willing to contribute the feature

## Community

- **GitHub Issues**: Bug reports and feature requests
- **Discussions**: Questions and general discussion
- **Pull Requests**: Code contributions

## License

By contributing to Optopsy, you agree that your contributions will be licensed under the AGPL-3.0 License.

## Questions?

If you have questions about contributing, feel free to:
- Open a GitHub Discussion
- Create an issue with the "question" label
- Check existing issues and documentation

Thank you for contributing to Optopsy!

## Strategy output contracts

Strategy engines receive an immutable `OutputSpec` from `optopsy.definitions`.
`raw_columns` defines the required public projection for `raw=True`, `group_by`
defines the aggregation keys, and `optional_raw_columns` lists fields appended
only when present. These definitions describe output, not every intermediate
column used during evaluation or pricing.

Reuse the family specifications for singles, shared-strike pairs, multi-leg
strategies, calendars, and diagonals. Use `dataclasses.replace` when a strategy
needs different grouping keys, as stock-backed strategies do. Required fields
missing from a nonempty raw result raise a descriptive error; empty results
retain the declared column shape. The historical `*_internal_cols` and
`*_external_cols` lists remain compatibility copies and must not be used to
configure new engine code.

## Strategy-to-simulator contract

Every built-in `StrategySpec` declares a `TradeLayout`: `SINGLE`, `MULTI`, or
`CALENDAR`. The simulator selects the matching normalization adapter directly.
Custom strategies can opt into the same contract by supplying `trade_layout`
when constructing a `StrategySpec`; existing callables and specifications
without a layout retain the legacy column-detection adapter.

`TradeSchema` in `optopsy.trade_schema` validates required raw price columns and
real numeric dtype families before candidate selection. Additional feature
columns are allowed. Entry dates may be explicit or derived from expiration
and DTE, as documented by the schema's alternatives. Normalized trades have
required datetime columns, signed `entry_cost`/`exit_proceeds`, and numeric
returns and commission. Negative entry cost means a credit. Dates cannot be
missing, and entry must not be after exit. Returns may remain NaN when the
strategy deliberately guards an undefined return basis. Validation occurs at
the simulation boundary; intermediate pricing/evaluation frames retain their
own shapes and remain vectorized DataFrames.

Candidate selection uses the declared layout's entry-price column and unsigned
premium versus signed-cost convention, just like normalization. Extra feature
columns must not change premium ranking or commission-adjusted returns. Resolved
entry dates are checked before grouping, using the same explicit-date precedence
as normalization; missing dates are errors rather than candidates to discard.

## Plugin tool contracts

New Chat UI tool plugins should return a `ToolRegistration` containing
`ToolDefinition` values from `optopsy.plugins`. Each definition binds the name,
description, Pydantic argument model, and handler so the published schema and
runtime validator come from the same model:

```python
from optopsy.plugins import ToolDefinition, ToolRegistration

def register_tools():
    return ToolRegistration((
        ToolDefinition("my_tool", my_handler, MyToolArgs, "Describe my tool"),
    ))
```

Existing dictionary registrations with `schemas`, `handlers`, `models`, and
`descriptions` remain supported. Tool handlers keep the existing six-argument
calling convention; see [Plugins](plugins.md#tool-plugins) for details.
