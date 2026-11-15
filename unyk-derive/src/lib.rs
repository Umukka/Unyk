//! Derive macros for Unyk.
#![warn(missing_docs)]

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, Index, LitStr, Member, Path, parse_macro_input, parse_quote};

/// Derives `unyk::ml::FeatureEncoding` by concatenating each field's encoding.
///
/// Fields are encoded in declaration order. Every field type must implement
/// `unyk::ml::FeatureEncoding`. Named, tuple, and unit structs are supported;
/// enums and unions are rejected. Field types receive explicit encoding bounds.
///
/// Generated encoders accept any supported floating-point output type and
/// initialize only their `FEATURE_SIZE` prefix. Use
/// `#[feature_encoding(crate = "renamed_unyk::ml")]` when the library is renamed.
///
/// Unsupported item kinds are rejected:
///
/// ```compile_fail
/// #[derive(unyk_derive::FeatureEncoding)]
/// enum Unsupported { Value(u32) }
/// ```
///
/// Every field needs its own encoding implementation:
///
/// ```compile_fail
/// #[derive(unyk_derive::FeatureEncoding)]
/// struct Unsupported { text: String }
/// ```
///
/// Invalid configuration is reported at the attribute:
///
/// ```compile_fail
/// #[derive(unyk_derive::FeatureEncoding)]
/// #[feature_encoding(unknown = "unyk::ml")]
/// struct Unsupported(u32);
/// ```
#[proc_macro_derive(FeatureEncoding, attributes(feature_encoding))]
pub fn derive_feature_encoding(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand_feature_encoding(input) {
        Ok(expanded) => expanded.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Validates the struct and path attribute, then emits bounded, ordered field encoders.
fn expand_feature_encoding(input: DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let mut trait_path: Path = parse_quote!(::unyk::ml::FeatureEncoding);
    for attr in input
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("feature_encoding"))
    {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("crate") {
                let path: LitStr = meta.value()?.parse()?;
                let parsed_path: Path = syn::parse_str(&path.value())?;
                trait_path = parse_quote!(#parsed_path::FeatureEncoding);
                Ok(())
            } else {
                Err(meta.error("expected `crate = \"path\"`"))
            }
        })?;
    }
    let mut module_path = trait_path.clone();
    module_path.segments.pop();
    module_path.segments.pop_punct();
    let name = input.ident;
    let fields = match input.data {
        Data::Struct(data) => data.fields,
        _ => {
            return Err(syn::Error::new_spanned(
                name,
                "FeatureEncoding can only be derived for structs",
            ));
        }
    };

    let field_infos: Vec<_> = fields
        .iter()
        .enumerate()
        .map(|(index, field)| {
            let member = field
                .ident
                .clone()
                .map(Member::Named)
                .unwrap_or_else(|| Member::Unnamed(Index::from(index)));
            (member, field.ty.clone())
        })
        .collect();

    let mut generics = input.generics;
    {
        let where_clause = generics.make_where_clause();
        for (_, field_type) in &field_infos {
            where_clause.predicates.push(parse_quote!(
                #field_type: #trait_path
            ));
        }
    }
    // Method type parameters share a namespace with the surrounding impl's
    // type/const parameters, even though their generated name is an internal detail.
    let mut output_type = format_ident!("__UnykFeatureFloat");
    let mut suffix = 0usize;
    while generics
        .type_params()
        .any(|param| param.ident == output_type)
        || generics
            .const_params()
            .any(|param| param.ident == output_type)
    {
        suffix += 1;
        output_type = format_ident!("__UnykFeatureFloat{suffix}");
    }
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();

    let field_sizes = field_infos
        .iter()
        .map(|(_, field_type)| quote!(<#field_type as #trait_path>::FEATURE_SIZE));

    let writes = field_infos.iter().map(|(member, field_type)| {
        quote! {
            let size = <#field_type as #trait_path>::FEATURE_SIZE;
            let (field, rest) = out.split_at_mut(size);
            #trait_path::write_feature_encoding(&self.#member, field);
            out = rest;
        }
    });
    Ok(quote! {
        impl #impl_generics #trait_path for #name #ty_generics #where_clause {
            const FEATURE_SIZE: usize = 0usize #(+ #field_sizes)*;
            fn write_feature_encoding<#output_type: #module_path::FeatureFloat>(
                &self, mut out: #module_path::OutputBuffer<'_, #output_type>
            ) {
                assert!(out.len() >= Self::FEATURE_SIZE);
                #(#writes)*
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn enums_and_unions_report_the_unsupported_item() {
        for input in [
            parse_quote!(
                enum Input {
                    One,
                }
            ),
            parse_quote!(union Input { value:u32 }),
        ] {
            assert!(
                expand_feature_encoding(input)
                    .unwrap_err()
                    .to_string()
                    .contains("only be derived for structs")
            );
        }
    }
    #[test]
    fn unknown_configuration_and_invalid_paths_are_rejected() {
        let unknown = parse_quote!(
            #[feature_encoding(unknown = "x")]
            struct Input(u32);
        );
        assert!(
            expand_feature_encoding(unknown)
                .unwrap_err()
                .to_string()
                .contains("expected `crate")
        );
        let invalid = parse_quote!(
            #[feature_encoding(crate = "not a path!")]
            struct Input(u32);
        );
        assert!(expand_feature_encoding(invalid).is_err());
        let wrong_type = parse_quote!(
            #[feature_encoding(crate = 123)]
            struct Input(u32);
        );
        assert!(expand_feature_encoding(wrong_type).is_err());
    }
}
