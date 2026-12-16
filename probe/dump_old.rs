use napkin::{price, profile, validation};
fn main() {
    for p in profile::builtin() { println!("{p:?}"); }
    for c in profile::collectives() { println!("{c:?}"); }
    for r in price::builtin() { println!("{r:?}"); }
    for c in validation::cases().unwrap() { println!("{c:?}"); }
}
