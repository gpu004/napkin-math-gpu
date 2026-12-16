fn main() {
    let h100 = napkin::profile::find("h100").unwrap().measured.as_ref().unwrap();
    println!("Measured.probe = {:?}, PriceRecord.probe = {:?}", h100.probe, napkin::price::find("modal-h100").unwrap().probe);
}
