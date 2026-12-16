use napkin::{price, profile, validation};
fn main() {
    for p in profile::builtin().unwrap() { println!("{p:?}"); }
    for c in profile::collectives().unwrap() { println!("{c:?}"); }
    for r in price::builtin().unwrap() { println!("{r:?}"); }
    for c in validation::cases().unwrap() { println!("{c:?}"); }
}
