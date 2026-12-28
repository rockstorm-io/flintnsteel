use syn::{Attribute, DeriveInput, Expr, GenericParam, Generics, Lifetime, LifetimeParam, Lit, Meta, MetaNameValue};
use syn::spanned::Spanned;
use syn::visit_mut::VisitMut;
use proc_macro2::Span;

use crate::{Error, ErrorType};

/// [`VisitMut`] implementation which swaps `self.target` lifetime with `'clone_in`
pub struct SwapLifetime<'a> {
    target: &'a Lifetime,
}

impl<'a> SwapLifetime<'a> {
    /// Creates a new [`SwapLifetime`]
    #[inline]
    pub fn new(target: &'a Lifetime) -> Self {
        Self { target }
    }
}

impl VisitMut for SwapLifetime<'_> {
    fn visit_lifetime_mut(&mut self, l: &mut Lifetime) {
        if l == self.target {
            let swap = Lifetime::new("'clone_in", Span::call_site());
            *l = swap;
        }
    }
}

/// Searches for a lifetime specified in `#[clone(lifetime = ...)]` attribute
pub fn resolve_lifetime(input: &DeriveInput) -> Result<Option<Lifetime>, Error> {
    let lifetime = parse_lifetime(&input.attrs)?
        .or_else(|| {
            let first = input.generics.lifetimes().next();
            first.cloned().map(|l| l.lifetime)
        });

    Ok(lifetime)
}

/// Creates `'clone_in` lifetime and inserts it into `generics`, returning a clone of it
pub fn create_lifetime(generics: &mut Generics) -> Lifetime {
    let lifetime = Lifetime::new("'clone_in", Span::call_site());
    generics.params.insert(0, GenericParam::Lifetime(LifetimeParam::new(lifetime)));

    generics.lifetimes()
        .next()
        .map(|p| p.lifetime.clone())
        .unwrap()
}

/// Parses `#[clone(lifetime = ...)]` attribute in `attrs`
fn parse_lifetime(attrs: &[Attribute]) -> Result<Option<Lifetime>, Error> {
    let mut lifetime = None;
    for attr in attrs {
        if attr.path().is_ident("clone") {
            match &attr.meta {
                Meta::List(value) if let Ok(meta) = syn::parse2::<MetaNameValue>(value.tokens.clone()) => {
                    parse_lifetime_meta(&meta, &mut lifetime)?;
                }
                _ => return Err(Error::new(ErrorType::UnexpectedMetaFormat).with_span(attr.span())),
            }
        }
    }

    Ok(lifetime)
}

/// Attempts to parse lifetime from a `lifetime = "..."` meta.
/// 
/// Returns error if `lifetime.is_some()` or if parsing the value failed
fn parse_lifetime_meta(meta: &MetaNameValue, lifetime: &mut Option<Lifetime>) -> Result<(), Error> {
    if meta.path.is_ident("lifetime") {
        if lifetime.is_some() {
            return Err(Error::new(ErrorType::DuplicateKey { key: "lifetime" }).with_span(meta.span()));
        }

        let expr = &meta.value;
        match expr {
            Expr::Lit(lit) if let Lit::Str(str) = &lit.lit => {
                let string = str.value();
                let value = syn::parse_str::<syn::Lifetime>(&string)
                    .map_err(|_| Error::new(ErrorType::InvalidExpr { expr: string }))?;

                *lifetime = Some(value);
                Ok(())
            },
            _ => Err(Error::new(ErrorType::UnexpectedExprType)),
        }
    } else {
        let key = meta.path.get_ident().map_or_default(|i| i.to_string().into_boxed_str());
        Err(Error::new(ErrorType::UnknownKey { key }))
    }
}