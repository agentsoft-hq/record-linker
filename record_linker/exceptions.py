"""Custom exception hierarchy for record-linker."""


class RecordLinkerError(Exception):
    """Base exception for all record-linker errors.

    All exceptions raised by the record-linker library are subclasses of
    this exception, making it easy to catch any library-specific error.
    """


class MissingFieldError(RecordLinkerError):
    """Raised when a configured field name is absent from the DataFrame.

    Parameters
    ----------
    field_name : str
        The name of the missing field.
    available_fields : list[str]
        The fields actually present in the DataFrame.

    Examples
    --------
    >>> raise MissingFieldError("dob", ["name", "address"])
    MissingFieldError: Field 'dob' not found in DataFrame. Available fields: name, address
    """

    def __init__(self, field_name: str, available_fields: list[str]) -> None:
        self.field_name = field_name
        self.available_fields = available_fields
        available = ", ".join(available_fields) if available_fields else "(none)"
        super().__init__(
            f"Field '{field_name}' not found in DataFrame. "
            f"Available fields: {available}"
        )


class InvalidComparatorError(RecordLinkerError):
    """Raised when an unknown comparator name is used in FieldConfig.

    Parameters
    ----------
    comparator : str
        The invalid comparator name.
    valid_comparators : list[str]
        The list of valid comparator names.

    Examples
    --------
    >>> raise InvalidComparatorError("fuzzy", ["jaro_winkler", "exact"])
    InvalidComparatorError: Unknown comparator 'fuzzy'. Valid comparators: jaro_winkler, exact
    """

    def __init__(self, comparator: str, valid_comparators: list[str]) -> None:
        self.comparator = comparator
        self.valid_comparators = valid_comparators
        valid = ", ".join(valid_comparators)
        super().__init__(
            f"Unknown comparator '{comparator}'. Valid comparators: {valid}"
        )


class InvalidBlockingMethodError(RecordLinkerError):
    """Raised when an unknown blocking method is used in BlockingRule.

    Parameters
    ----------
    method : str
        The invalid blocking method name.
    valid_methods : list[str]
        The list of valid blocking method names.
    """

    def __init__(self, method: str, valid_methods: list[str]) -> None:
        self.method = method
        self.valid_methods = valid_methods
        valid = ", ".join(valid_methods)
        super().__init__(
            f"Unknown blocking method '{method}'. Valid methods: {valid}"
        )


class ConfigValidationError(RecordLinkerError):
    """Raised when a YAML/JSON config file has invalid structure or values.

    Parameters
    ----------
    message : str
        A description of the validation error.

    Examples
    --------
    >>> raise ConfigValidationError("Missing required key 'fields'")
    ConfigValidationError: Missing required key 'fields'
    """


class BlockingRequiredWarning(UserWarning):
    """Warning issued when no blocking rules are provided for a large DataFrame.

    Issued (not raised) when ``n > 500`` and no blocking rules are configured.
    The library will proceed with a full cartesian product, which may be slow.
    """
