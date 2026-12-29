//! This crate contains `CloneIn` derive macro for joint use with `flintnsteel` crate.
//!
//! See [`CloneIn`] documentation for examples.
//!
//! [`CloneIn`]: derive_clone_in

use syn::{parse_macro_input, DeriveInput};
use proc_macro2::Span;
use quote::quote_spanned;

use core::fmt::{Display, Formatter};

use crate::clone_in::clone_in_impl;

mod clone_in;
mod lifetime;

/// Error returned by [`clone_in_impl`]
struct Error {
    span: Option<Span>,
    ty: ErrorType,
}

impl Error {
    /// Creates a new [`Error`]
    #[inline]
    fn new(ty: ErrorType) -> Self {
        Self { span: None, ty }
    }

    /// Adds a `proc_macro2::Span` to this error
    #[inline]
    fn with_span(self, span: Span) -> Error {
        Error { span: Some(span), ..self }
    }

    /// Returns span of this error if it exists, or calls [`Span::call_site`]
    #[inline]
    fn span(&self) -> Span {
        self.span.unwrap_or_else(Span::call_site)
    }
}

/// Kind of an error
enum ErrorType {
    UnexpectedMetaFormat,
    UnexpectedMetaType,
    UnexpectedExprType,
    UnsupportedForm,
    DuplicateKey {
        key: &'static str,
    },
    UnknownKey {
        key: Box<str>,
    },
    InvalidExpr {
        expr: String,
    },
    ReservedLifetimeParameter,
}

impl Display for Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match &self.ty {
            ErrorType::UnexpectedMetaFormat => f.write_str("unexpected meta format"),
            ErrorType::UnexpectedMetaType => f.write_str("unexpected meta type"),
            ErrorType::UnexpectedExprType => f.write_str("unexpected expr type"),
            ErrorType::UnsupportedForm => f.write_str("unsupported form"),
            ErrorType::DuplicateKey { key } => write!(f, "duplicate attribute key '{}'", key),
            ErrorType::UnknownKey { key } => write!(f, "unknown attribute key '{}'", key),
            ErrorType::InvalidExpr { expr } => write!(f, "invalid expression '{}'", expr),
            ErrorType::ReservedLifetimeParameter => f.write_str("'clone_in can't be used as a lifetime parameter"),
        }
    }
}

/// Implements `CloneIn` trait for a struct or an enum.
///
/// The macro will automatically resolve lifetime of the arena allocator
/// either by taking the first lifetime, or using lifetime specified in
/// container-level attribute.
///
/// Implementations return values cloned onto the stack, meaning `CloneIn::Cloned` type will be
/// `Self<'new>` instead of `'new Self<'new>` assuming the first lifetime is the allocator
/// lifetime.
///
/// # Container attribute
///
/// The `#[clone(lifetime = "...")]` attribute is used to define the lifetime
/// which will be assumed to be the only lifetime bound to `Arena` allocator.
///
/// ### Example
///
/// ```ignore
/// use flintnsteel_derive::CloneIn;
///
/// #[derive(CloneIn)]
/// #[clone(lifetime = "'b")]
/// struct Runway<'a, 'b> {
///     departures: Box<'b, [usize]>, // Arena allocated
///     #[clone] // 'a doesn't outlive arena, so Clone it instead
///     id: &'a str,
/// }
/// ```
///
/// # Field attributes
///
/// If a field type doesn't have `CloneIn` implementation, generated code can use `Clone`
/// trait implementation. The macro accepts `#[clone]` or `#[clone(skip)]` attributes
/// for such field.
///
/// # Examples
///
/// Primitive `?Sized` types (`str`, `[T]`) does have `CloneIn` implemented, but only though
/// immutable reference. And, since the macro uses field's type verbatim when calling
/// the trait implementation, passing such types will result in a compile-time error.
/// 
/// This can be worked around by wrapping the type in `Box`, as done in the examples below.
/// 
/// Allocate two strings inside an arena:
///
/// ```ignore
/// use flintnsteel_derive::CloneIn;
/// use flintnsteel::boxed::Box;
///
/// #[derive(CloneIn)]
/// struct DoubleStr<'a> {
///     name: Box<'a, str>,
///     id: Box<'a, str>,
/// }
/// ```
///
/// If value has to be allocated inside an arena, consider using `Box` type:
///
/// ```ignore
/// use flintnsteel_derive::CloneIn;
/// use flintnsteel::boxed::Box;
///
/// #[derive(CloneIn)]
/// struct Ast<'a> {
///     kind: Box<'a, AstKind>,
///     start: usize,
/// }
///
/// #[derive(CloneIn)]
/// enum AstKind {
///     // ...
/// }
/// ```
#[proc_macro_derive(CloneIn, attributes(clone))]
pub fn derive_clone_in(item: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let input = parse_macro_input!(item as DeriveInput);
    match clone_in_impl(input) {
        Ok(tokens) => tokens.into(),
        Err(e) => {
            let message = e.to_string();
            let error = quote_spanned! { e.span() =>
                core::compile_error!(#message);
            };

            error.into()
        }
    }
}