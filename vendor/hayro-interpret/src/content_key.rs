//! Craft patch: tells whether a page's content is what it was in another copy of the document.

use hayro_syntax::object::dict::keys::{CONTENTS, OCPROPERTIES, PARENT, RESOURCES};
use hayro_syntax::object::{Dict, MaybeRef, Object, ObjectIdentifier};
use hayro_syntax::page::Page;
use siphasher::sip128::{Hasher128, SipHasher13};
use std::collections::HashSet;
use std::hash::Hasher;

/// Objects followed for a key. A page with more has none, and is read again for each copy.
const MAX_OBJECTS: usize = 200_000;

/// A key for everything the page's own content is drawn from: its streams, its resources and what
/// they lead to, its boxes, and the document's layers. Annotations have no part in it, so moving a
/// comment leaves it as it was. `None` for a page with too many objects to follow.
pub fn page_content_key(page: &Page<'_>) -> Option<u128> {
    let xref = page.xref();
    let mut key = Key { hasher: SipHasher13::new(), seen: HashSet::new(), next: Vec::new() };
    let (width, height) = page.render_dimensions();
    key.hasher.write_u32(width.to_bits());
    key.hasher.write_u32(height.to_bits());
    for c in page.initial_transform(true).as_coeffs() {
        key.hasher.write_u64(c.to_bits());
    }
    let crop = page.intersected_crop_box();
    for side in [crop.x0, crop.y0, crop.x1, crop.y1] {
        key.hasher.write_u64(side.to_bits());
    }
    key.value(page.raw().get_raw::<Object<'_>>(CONTENTS));
    // The nearest dictionary with resources, as they are inherited.
    let mut dict = page.raw().clone();
    for _ in 0..64 {
        if dict.contains_key(RESOURCES) {
            key.value(dict.get_raw::<Object<'_>>(RESOURCES));
            break;
        }
        let Some(parent) = dict.get::<Dict<'_>>(PARENT) else { break };
        dict = parent;
    }
    // The page's transparency group, and what decides its layers.
    key.value(page.raw().get_raw::<Object<'_>>(b"Group" as &[u8]));
    if let Some(root) = xref.get::<Dict<'_>>(xref.root_id()) {
        key.value(root.get_raw::<Object<'_>>(OCPROPERTIES));
    }
    while let Some(id) = key.next.pop() {
        if key.seen.len() > MAX_OBJECTS {
            return None;
        }
        key.hasher.write_i32(id.obj_number);
        key.hasher.write_i32(id.gen_number);
        if let Some(object) = xref.get::<Object<'_>>(id) {
            key.object(&object);
        }
    }
    Some(key.hasher.finish128().as_u128())
}

struct Key {
    hasher: SipHasher13,
    seen: HashSet<ObjectIdentifier>,
    /// Objects referred to and not hashed yet.
    next: Vec<ObjectIdentifier>,
}

impl Key {
    fn bytes(&mut self, bytes: &[u8]) {
        self.hasher.write_usize(bytes.len());
        self.hasher.write(bytes);
    }

    fn value(&mut self, value: Option<MaybeRef<Object<'_>>>) {
        match value {
            None => self.hasher.write_u8(0),
            Some(MaybeRef::Ref(r)) => {
                let id = ObjectIdentifier::from(r);
                self.hasher.write_u8(1);
                self.hasher.write_i32(id.obj_number);
                self.hasher.write_i32(id.gen_number);
                self.follow(id);
            }
            Some(MaybeRef::NotRef(object)) => self.object(&object),
        }
    }

    fn follow(&mut self, id: ObjectIdentifier) {
        if self.seen.insert(id) {
            self.next.push(id);
        }
    }

    /// Hash what an object says, however it is written: a document saved again reads the same.
    fn object(&mut self, object: &Object<'_>) {
        match object {
            Object::Dict(dict) => self.dict(dict, false),
            Object::Stream(stream) => {
                self.dict(stream.dict(), true);
                self.bytes(&stream.raw_data());
            }
            Object::Array(array) => {
                self.hasher.write_u8(5);
                for value in array.raw_iter() {
                    self.value(Some(value));
                }
                self.hasher.write_u8(6);
            }
            Object::Name(name) => {
                self.hasher.write_u8(7);
                self.bytes(name.as_ref());
            }
            Object::String(string) => {
                self.hasher.write_u8(8);
                self.bytes(string.as_ref());
            }
            Object::Number(number) => {
                self.hasher.write_u8(9);
                self.hasher.write_u64(number.as_f64().to_bits());
            }
            Object::Boolean(on) => self.hasher.write_u8(2 + u8::from(*on)),
            Object::Null(_) => self.hasher.write_u8(4),
        }
    }

    fn dict(&mut self, dict: &Dict<'_>, stream: bool) {
        self.hasher.write_u8(10);
        for (name, value) in dict.entries() {
            match name.as_ref() {
                // The data is hashed with its length.
                b"Length" if stream => continue,
                // The way back up to the pages leads to every page and its annotations.
                b"Parent" | b"P" | b"Pg" if matches!(value, MaybeRef::Ref(_)) => continue,
                _ => {}
            }
            self.bytes(name.as_ref());
            self.value(Some(value));
        }
        self.hasher.write_u8(11);
    }
}
