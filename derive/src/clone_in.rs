use crate::lifetime::{resolve_lifetime, SwapLifetime, create_lifetime};
use crate::{Error, ErrorType};

use syn::{Data, DataEnum, DataStruct, DeriveInput, Field, Fields, Index, Member, Meta, Path};
use syn::spanned::Spanned;
use syn::visit_mut::VisitMut;

use proc_macro2::{Ident, Span, TokenStream};
use quote::{format_ident, quote, ToTokens};
use crate::ErrorType::InvalidExpr;

/// Implements `CloneIn` trait for a struct or an enum, or returns [`Error`]
pub fn clone_in_impl(mut input: DeriveInput) -> Result<TokenStream, Error> {
    let lifetime = resolve_lifetime(&input)?;
    let impl_clone = match input.data {
        Data::Struct(data) => impl_struct(data, &input.ident)?,
        Data::Enum(data) => impl_enum(data)?,
        Data::Union(_) => return Err(Error::new(ErrorType::UnsupportedForm))
    };

    let mut generics = input.generics.clone();
    let alloc_lifetime = create_lifetime(&mut generics);

    let ident = &input.ident;
    let (_, ty_generics, where_clause) = input.generics.split_for_impl();
    let (impl_generics, _, _) = generics.split_for_impl();
    
    // To swap allocator lifetime we need a separate clone of generics because the impl declaration
    // should have source lifetimes.
    //
    // Follow both of these requirements by: cloning `input.generics` once to push the new lifetime,
    // store token stream containing source lifetimes in `impl_decl`, and reuse preserved `input.generics`
    // to create Cloned type generics. This will end up with only two Generics instead of three

    let impl_decl = quote! {
        impl #impl_generics CloneIn<#alloc_lifetime> for #ident #ty_generics #where_clause
    };

    if let Some(l) = &lifetime {
        if l == &alloc_lifetime {
            return Err(Error::new(ErrorType::ReservedLifetimeParameter))
        }

        let mut visitor = SwapLifetime::new(l);
        visitor.visit_generics_mut(&mut input.generics);
    }

    let (_, cloned_generics, _) = input.generics.split_for_impl();
    let impl_trait = quote! {
        #impl_decl {
            type Cloned = #ident #cloned_generics;
            fn clone_in(&self, __arena: &#alloc_lifetime Arena) -> Self::Cloned {
                #impl_clone
            }
        }
    };

    Ok(quote! {
        #[doc(hidden)]
        const _: () = {
            use flintnsteel::boxed::CloneIn;
            use flintnsteel::Arena;

            #[automatically_derived]
            #impl_trait
        };
    })
}

/// Generates body of `clone_in` method for a struct, returning an [`Error`] if failed
fn impl_struct(data: DataStruct, ident: &Ident) -> Result<TokenStream, Error> {
    let impl_fields = impl_fields::<true, _>(data.fields.iter())?;
    let impl_constructor = impl_constructor(&data.fields);

    let impl_struct = match &data.fields {
        Fields::Named(_) => quote! {
            #impl_fields
            Self::Cloned #impl_constructor
        },
        Fields::Unnamed(_) => quote! {
            #impl_fields
            #ident #impl_constructor
        },
        Fields::Unit => quote! {
            #ident
        }
    };

    Ok(impl_struct)
}

/// Implements constructor (initialization) for `fields`, using [`provate_decl_iter`]
/// at the source of identifiers
fn impl_constructor(fields: &Fields) -> TokenStream {
    let field_idents = private_decl_iter(fields.len());
    match fields {
        Fields::Named(_) => {
            let initializations = fields.iter()
                .map(|f| &f.ident)
                .zip(field_idents)
                .map(|(ident, field_ident)| {
                    quote! { #ident: #field_ident }
                });

            quote! { { #(#initializations),* } }
        },
        Fields::Unnamed(_) => {
            quote! { ( #(#field_idents),* ) }
        },
        Fields::Unit => quote! {}
    }
}

/// Implements body of `clone_in` method for an enum
fn impl_enum(data: DataEnum) -> Result<TokenStream, Error> {
    if data.variants.is_empty() {
        return Ok(quote! { Self::Cloned });
    }
    
    let mut match_arms = Vec::with_capacity(data.variants.len());
    for variant in data.variants {
        let ident = &variant.ident;

        let impl_fields = impl_fields::<false, _>(variant.fields.iter())?;
        let impl_constructor = impl_constructor(&variant.fields);

        let pattern = match &variant.fields {
            Fields::Named(_) => {
                let variant_idents = variant.fields.iter()
                    .map(|f| f.ident.as_ref().unwrap());

                quote! {
                    Self::#ident { #(#variant_idents),* }
                }
            },
            Fields::Unnamed(_) => {
                let len = variant.fields.len();
                let anon_idents = anon_ident_iter().take(len);
                quote! {
                    Self::#ident (#(#anon_idents),*)
                }
            },
            _ => quote! {
                Self::#ident
            }
        };

        match_arms.push(quote! {
            #pattern => {
                #impl_fields
                Self::Cloned::#ident #impl_constructor
            }
        })
    }

    Ok(quote! {
        match self {
            #(#match_arms),*
        }
    })
}

/// Generates variable declarations for `fields` iterator, using [`private_decl_iter`]
/// as the source of their identifiers.
///
/// If `STRUCT` is true, the method will use access fields from `self`
fn impl_fields<'a, const STRUCT: bool, I>(fields: I) -> Result<TokenStream, Error>
where
    I: Iterator<Item = &'a Field>,
{
    let len = fields.size_hint().0;

    let mut field_declarations = Vec::with_capacity(len);
    let mut private_idents = private_decl_iter(len);
    let mut anon_idents = anon_ident_iter();

    for (idx, field) in fields.enumerate() {
        let ident = if STRUCT {
            let member = impl_struct_member(field, idx);
            quote! { self.#member }
        } else {
            field.ident.clone()
                .unwrap_or_else(|| anon_idents.next().unwrap())
                .to_token_stream()
        };

        let skip = is_skip(field)?;
        let impl_value = if skip {
            let ty = &field.ty;
            quote! {
                <#ty as core::clone::Clone>::clone(&#ident);
            }
        } else {
            quote! {
                #ident.clone_in(__arena);
            }
        };

        let name = private_idents.next().unwrap();
        field_declarations.push(quote! { let #name = #impl_value });
    }

    Ok(quote! { #(#field_declarations)* })
}

/// Maps optional field ident to [`Member`], using `idx` if the value is `None`
#[inline]
fn impl_struct_member(field: &Field, idx: usize) -> Member {
   field.ident
        .clone()
        .map(Member::Named)
        .unwrap_or_else(|| Member::Unnamed(Index::from(idx)))
}

/// Creates an `n` times iterator which returns `__field{idx}` identifiers
#[inline]
fn private_decl_iter(n: usize) -> impl Iterator<Item = Ident> {
    (0..n).into_iter()
        .map(|i| format_ident!("__field{}", i))
}

/// Creates a cycling iterator, which returns unique short identifiers
#[inline]
fn anon_ident_iter() -> impl Iterator<Item = Ident> {
    ('a'..='z').into_iter()
        .cycle()
        .enumerate()
        .map(|(i, b)| {
            Ident::new(&format!("{}{}", b, i / 26), Span::call_site())
        })
}

/// Returns `true` if `field` requires the macro to use `Clone` trait implementation,
/// or `false` otherwise.
///
/// Checks all attributes of the field. If parsing failed, returns [`Error`]
#[inline]
fn is_skip(field: &Field) -> Result<bool, Error> {
    let mut skip = false;
    for attr in &field.attrs {
        if attr.path().is_ident("clone") {
            match &attr.meta {
                Meta::List(meta) => {
                    // Check for errors, `skip` path is optional
                    let path = syn::parse2::<Path>(meta.tokens.clone())
                        .map_err(|_| Error::new(InvalidExpr { expr: meta.tokens.to_string() }))?;
                    if !path.is_ident("skip") {
                        return Err(Error::new(ErrorType::UnexpectedMetaType).with_span(path.span()));
                    }
                }
                Meta::Path(_) => {},
                _ => return Err(Error::new(ErrorType::UnexpectedMetaFormat).with_span(attr.span())),
            }

            if skip {
                return Err(Error::new(ErrorType::DuplicateKey { key: "clone" }).with_span(attr.span()));
            }
            skip = true;
        }
    }
    Ok(skip)
}